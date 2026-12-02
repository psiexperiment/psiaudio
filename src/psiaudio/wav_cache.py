'''
Prepared copies of wav (or FLAC) files for long-form playback.

Resampling a long wav file (e.g., an hour of speech) to the output's sampling
rate when the experiment starts is slow and needs several times the file's
size in memory. Instead, `prepare_wav` resamples it once, ahead of time
(usually through the ``psiaudio-prepare-wavs`` command), and saves:

* the resampled samples as a float32 ``.npy`` file that can be memory-mapped,
  and
* a JSON sidecar with what is needed at playback without reading the
  samples: the source file's size, modification time and SHA-256, the
  number of samples, the peak and the sums needed for whole-file and
  active-only (silence excluded) RMS, and the power in fractional-octave
  bands (see `psiaudio.util.band_power`), for weighting the calibration by
  the file's spectrum when setting its level. Sums, rather than the RMS or a
  normalized spectrum, are saved so those of several files pooled together
  (e.g., a whole corpus) can be computed from the sidecars (see `pooled_rms`
  and `pooled_spectrum`). Sidecars written before the spectrum was added get
  it the first time they are read (`load_prepared_info`).

Both go in a ``.psiaudio-cache`` folder next to the wav file, named after the
file and the sampling rate, so one wav file can be prepared for several
rates. `load_prepared` refuses a prepared copy that is missing or no longer
matches its source and names the command that prepares it.

Samples are converted from the wav file's format with the corrected scaling
(``legacy_scaling=False``, see `psiaudio.stim.wav_to_float`). FLAC files are
read with `soundfile`, which scales integer samples the same way. Only mono
files are supported.
'''
import logging
log = logging.getLogger(__name__)

import argparse
import datetime as dt
from fractions import Fraction
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


#: Extensions of the sound files that can be prepared (wav is read with scipy,
#: FLAC with soundfile).
EXTENSIONS = ('.wav', '.flac')

#: Folder, next to the wav files, that holds the prepared copies.
CACHE_DIR = '.psiaudio-cache'

#: Bumped when the format of the prepared copy changes, so older copies are
#: refused rather than misread.
CACHE_VERSION = 1

#: Defaults for the active (silence excluded) RMS. A frame is active if its
#: RMS is within `DEFAULT_SILENCE_THRESHOLD` dB of the 99th percentile of the
#: frame RMS of the file. The percentile, rather than the loudest frame, keeps
#: a few clicks or plosives from raising the threshold.
DEFAULT_FRAME_DURATION = 20e-3
DEFAULT_SILENCE_THRESHOLD = -40
ACTIVE_REFERENCE_PERCENTILE = 99

#: Settings of the spectrum saved in the sidecar (see
#: `psiaudio.util.band_power`).
SPECTRUM_BANDS_PER_OCTAVE = 12
SPECTRUM_F_MIN = 50

COMMAND = 'psiaudio-prepare-wavs'


class WavCacheError(Exception):
    '''
    The prepared copy of a wav file is missing or does not match its source.
    '''


def fs_label(fs):
    '''
    Sampling rate as it appears in the name of a prepared copy (e.g.,
    ``100000`` or ``97656.25``).
    '''
    return f'{float(fs):.6f}'.rstrip('0').rstrip('.')


def cache_paths(filename, fs):
    '''
    Paths of the prepared samples (``.npy``) and sidecar (``.json``) for
    `filename` resampled to `fs`.
    '''
    filename = Path(filename)
    base = f'{filename.name}.{fs_label(fs)}Hz'
    cache = filename.parent / CACHE_DIR
    return cache / f'{base}.npy', cache / f'{base}.json'


def prepare_command(filenames, fs):
    '''
    Command line that prepares `filenames` for `fs`, for error messages.
    '''
    if isinstance(filenames, (str, Path)):
        filenames = [filenames]
    files = ' '.join(f'"{f}"' for f in filenames)
    return f'{COMMAND} --fs {fs_label(fs)} {files}'


def file_sha256(filename, chunk_size=1 << 20):
    h = hashlib.sha256()
    with Path(filename).open('rb') as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _source_stat(filename):
    st = Path(filename).stat()
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def resample_ratio(fs_in, fs_out):
    '''
    Exact up/down factors for resampling from `fs_in` to `fs_out`. Rates are
    converted exactly (e.g., 97656.25 Hz is exact in binary), so the
    resampled file has exactly the duration of the source.
    '''
    ratio = Fraction(fs_out) / Fraction(fs_in)
    return ratio.numerator, ratio.denominator


def resample_chunked(x, fs_in, fs_out, write, chunk_samples=2**22):
    '''
    Polyphase resampling of `x`, a block at a time.

    Gives the same samples as resampling all of `x` with
    `scipy.signal.resample_poly` (to within floating point error), without
    holding the whole result in memory. Each block is resampled with enough
    of its neighbors on either side to fill the filter, and the samples they
    contribute are trimmed. Blocks start on multiples of `down` input samples,
    so each block's first output sample lands exactly on an output sample of
    the whole.

    Parameters
    ----------
    x : array
        Input samples (1D).
    fs_in, fs_out : float
        Sampling rates of `x` and of the result.
    write : callable
        Called as ``write(offset, samples)`` with each block of the result
        and its offset (in samples) in the result.
    chunk_samples : int
        Approximate number of input samples resampled at once.

    Returns
    -------
    n : int
        Number of samples in the result.
    '''
    up, down = resample_ratio(fs_in, fs_out)
    n_in = x.shape[-1]
    n_out = -(-n_in * up // down)
    if up == down == 1:
        for i in range(0, n_in, chunk_samples):
            write(i, np.asarray(x[i:i + chunk_samples], dtype=np.float64))
        return n_in

    # resample_poly's default filter has 10 zero crossings on each side at
    # the upsampled rate, i.e., 10 * max(up, down) taps per side. Pad each
    # block with at least that many input samples (rounded up to a multiple
    # of `down` so the pad maps onto whole output samples).
    half_taps = 10 * max(up, down)
    pad = -(-half_taps // up) + 1
    pad = -(-pad // down) * down
    step = max(1, chunk_samples // down) * down

    for i in range(0, n_in, step):
        lb = max(0, i - pad)
        ub = min(n_in, i + step + pad)
        block = np.asarray(x[lb:ub], dtype=np.float64)
        y = signal.resample_poly(block, up, down)
        # Output sample of the whole that `y[0]` corresponds to.
        trim = (i - lb) * up // down
        o_lb = i * up // down
        o_ub = min(n_out, -(-min(n_in, i + step) * up // down))
        write(o_lb, y[trim:trim + o_ub - o_lb])
    return n_out


def spectrum_stats(x, fs):
    '''
    Power of `x` in the bands saved in the sidecar (see
    `psiaudio.util.band_power`).
    '''
    from . import util
    frequency, power = util.band_power(
        x, fs, bands_per_octave=SPECTRUM_BANDS_PER_OCTAVE,
        f_min=SPECTRUM_F_MIN)
    return {
        'bands_per_octave': SPECTRUM_BANDS_PER_OCTAVE,
        'f_min': SPECTRUM_F_MIN,
        'frequency': frequency.tolist(),
        'power': power.tolist(),
    }


def _add_spectrum(filename, fs, info):
    '''
    Add the spectrum to a sidecar written before it was saved (computed from
    the prepared samples) and save it. Returns the updated sidecar.
    '''
    if 'spectrum' in info:
        return info
    npy_path, json_path = cache_paths(filename, fs)
    log.info('Adding the spectrum to the prepared copy of %s', filename)
    samples = np.load(npy_path, mmap_mode='r')
    try:
        info = {**info, 'spectrum': spectrum_stats(samples, fs)}
    finally:
        # Unmap now: Windows won't let a mapped file be replaced or deleted.
        del samples
    try:
        _write_json(json_path, info)
    except OSError as e:
        log.warning('Could not save the spectrum to %s: %s', json_path, e)
    return info


def _write_json(path, info):
    '''
    Write the sidecar `info` to `path` atomically: to a uniquely named
    temporary file next to it, then moved into place, so that a reader (e.g.,
    another process loading the same file) never sees it half written.
    '''
    fh = tempfile.NamedTemporaryFile('w', dir=path.parent,
                                     prefix=path.name + '.',
                                     suffix='.partial', delete=False,
                                     encoding='utf-8')
    tmp = Path(fh.name)
    try:
        with fh:
            json.dump(info, fh, indent=2)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _frame_levels(x, frame_samples, block_frames=4096):
    '''
    Sum of squares of each whole frame of `x` (a trailing partial frame is
    left out), read a block at a time.
    '''
    n_frames = x.shape[-1] // frame_samples
    result = np.empty(n_frames)
    for i in range(0, n_frames, block_frames):
        j = min(n_frames, i + block_frames)
        block = np.asarray(x[i * frame_samples:j * frame_samples],
                           dtype=np.float64)
        result[i:j] = (block.reshape(-1, frame_samples) ** 2).sum(axis=-1)
    return result


def active_stats(x, fs, frame_duration=DEFAULT_FRAME_DURATION,
                 threshold=DEFAULT_SILENCE_THRESHOLD):
    '''
    Sum of squares and number of samples of the active (non-silent) frames of
    `x`.

    `x` is cut into frames of `frame_duration`. A frame is active if its RMS
    is within `threshold` dB (a negative number) of the 99th percentile of
    the frame RMS. A trailing partial frame is left out.

    Returns
    -------
    sum_sq : float
    n : int
    '''
    frame_samples = max(1, int(round(frame_duration * fs)))
    ss = _frame_levels(x, frame_samples)
    if not ss.any():
        # No frames, or digital silence
        return 0.0, 0
    with np.errstate(divide='ignore'):
        level = 10 * np.log10(ss / frame_samples)
    # Silent frames are -inf dB. If the percentile falls among them,
    # interpolating gives -inf - -inf = nan (or -inf).
    with np.errstate(invalid='ignore'):
        reference = np.percentile(level, ACTIVE_REFERENCE_PERCENTILE)
    if not np.isfinite(reference):
        # Nearly all digital silence
        return 0.0, 0
    active = level >= reference + threshold
    return float(ss[active].sum()), int(active.sum() * frame_samples)


class _FlacReader:
    '''
    Float samples of a FLAC file, read on demand by slicing (as
    `resample_chunked` and `active_stats` read their input).
    '''

    def __init__(self, filename):
        try:
            import soundfile
        except ImportError as e:
            raise ImportError('Reading FLAC files requires the soundfile '
                              'package (pip install soundfile)') from e
        self.file = soundfile.SoundFile(str(filename))
        self.fs = self.file.samplerate
        self.channels = self.file.channels
        self.shape = (self.file.frames,)

    def __getitem__(self, s):
        if not isinstance(s, slice) or s.step not in (None, 1):
            raise IndexError('Only contiguous slices can be read')
        start, stop, _ = s.indices(self.shape[0])
        self.file.seek(start)
        return self.file.read(max(0, stop - start), dtype='float64',
                              always_2d=False)

    def close(self):
        self.file.close()


def _open_source(filename):
    '''
    Open a sound file for `prepare_wav`.

    Returns
    -------
    fs : float
        Sampling rate of the file.
    n_channels : int
        Number of channels.
    reader : object
        Has `shape` and returns float samples (full scale -1 to 1) when
        sliced. Has a `close` method.
    '''
    if Path(filename).suffix.lower() == '.flac':
        reader = _FlacReader(filename)
    else:
        reader = _WavReader(filename)
    return reader.fs, reader.channels, reader


class _WavReader:
    '''
    Float samples of a wav file, converted from the file's format a block at
    a time as it is sliced. The file is memory-mapped until `close` is called.
    '''

    def __init__(self, filename):
        self.fs, self._x = wavfile.read(filename, mmap=True)
        self.channels = 1 if self._x.ndim == 1 else self._x.shape[1]
        self.shape = self._x.shape[:1]

    def __getitem__(self, s):
        from .stim import wav_to_float
        # wav_to_float returns a copy, so no view of the map outlives close.
        return wav_to_float(self._x[s], legacy_scaling=False)

    def close(self):
        # Drop the only reference to the memory map so it is unmapped now.
        # Windows won't let a mapped file be overwritten, renamed or deleted
        # (e.g., when the source is edited after it was prepared).
        self._x = None


def source_info(filename):
    '''
    Sampling rate, length and number of channels of a wav or FLAC file, read
    without loading its samples.

    Returns
    -------
    info : dict
        `fs` (Hz), `n_samples`, `n_channels` and `duration` (s).
    '''
    fs, n_channels, reader = _open_source(filename)
    try:
        n_samples = int(reader.shape[0])
    finally:
        reader.close()
    return {
        'fs': float(fs),
        'n_samples': n_samples,
        'n_channels': int(n_channels),
        'duration': n_samples / fs,
    }


def prepare_wav(filename, fs, frame_duration=DEFAULT_FRAME_DURATION,
                silence_threshold=DEFAULT_SILENCE_THRESHOLD, force=False,
                chunk_samples=2**22):
    '''
    Resample `filename` to `fs` and save the prepared copy (see module
    docstring).

    Parameters
    ----------
    filename : {str, Path}
        Mono wav or FLAC file.
    fs : float
        Sampling rate of the output that will play the file.
    frame_duration : float
        Frame duration (s) for the active RMS (see `active_stats`).
    silence_threshold : float
        Threshold (dB, negative) for the active RMS (see `active_stats`).
    force : bool
        If False, a prepared copy that is already up to date (including the
        active RMS settings) is kept.
    chunk_samples : int
        Number of input samples resampled at once (see `resample_chunked`).

    Returns
    -------
    info : dict
        Contents of the sidecar.
    '''
    filename = Path(filename)
    npy_path, json_path = cache_paths(filename, fs)
    if not force:
        try:
            info = load_prepared_info(filename, fs, check_sha256=False)
            active = info['active']
            if active['frame_duration'] == frame_duration and \
                    active['threshold'] == silence_threshold:
                log.info('%s is already prepared for %s Hz', filename, fs)
                return info
        except WavCacheError:
            pass

    log.info('Preparing %s for %s Hz', filename, fs)
    stat = _source_stat(filename)
    file_fs, n_channels, x = _open_source(filename)
    if n_channels != 1:
        x.close()
        raise ValueError(f'{filename} has {n_channels} channels. Only mono '
                         'files are supported.')

    npy_path.parent.mkdir(exist_ok=True)
    up, down = resample_ratio(file_fs, fs)
    n_out = -(-x.shape[0] * up // down)
    tmp_path = npy_path.with_name(npy_path.name + '.partial')
    out = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=np.float32,
                                    shape=(n_out,))
    totals = {'sum_sq': 0.0, 'peak': 0.0}

    def write(offset, y):
        out[offset:offset + len(y)] = y
        if len(y):
            totals['sum_sq'] += float(np.sum(y ** 2))
            totals['peak'] = max(totals['peak'], float(np.abs(y).max()))

    try:
        resample_chunked(x, file_fs, fs, write, chunk_samples)
    finally:
        x.close()
    out.flush()
    active_sum_sq, active_n = active_stats(out, fs, frame_duration,
                                           silence_threshold)
    spectrum = spectrum_stats(out, fs)
    del out

    info = {
        'version': CACHE_VERSION,
        'source': {
            'name': filename.name,
            'sha256': file_sha256(filename),
            **stat,
        },
        'wav_fs': float(file_fs),
        'fs': float(fs),
        'n_samples': int(n_out),
        'legacy_scaling': False,
        'peak': totals['peak'],
        'sum_sq': totals['sum_sq'],
        'active': {
            'frame_duration': frame_duration,
            'threshold': silence_threshold,
            'reference_percentile': ACTIVE_REFERENCE_PERCENTILE,
            'sum_sq': active_sum_sq,
            'n': active_n,
        },
        'spectrum': spectrum,
        'created': dt.datetime.now().isoformat(),
    }
    tmp_path.replace(npy_path)
    _write_json(json_path, info)
    return info


def load_prepared_info(filename, fs, check_sha256=True):
    '''
    Read and check the sidecar of the prepared copy of `filename` for `fs`.

    The copy must exist, be in the current format and match the source by
    size and modification time. If only the modification time differs (e.g.,
    the files were copied to another computer) and `check_sha256` is True,
    the source's SHA-256 is compared instead.

    Raises
    ------
    WavCacheError
        If there is no usable prepared copy. The message names the command
        that prepares one.
    '''
    filename = Path(filename)
    npy_path, json_path = cache_paths(filename, fs)
    fix = f'Run: {prepare_command(filename, fs)}'
    if not filename.exists():
        raise WavCacheError(f'{filename} does not exist')
    if not (npy_path.exists() and json_path.exists()):
        raise WavCacheError(f'{filename} has not been prepared for '
                            f'{fs_label(fs)} Hz. {fix}')
    info = json.loads(json_path.read_text())
    if info.get('version') != CACHE_VERSION:
        raise WavCacheError(f'The prepared copy of {filename} is in an old '
                            f'format. {fix}')
    stat = _source_stat(filename)
    source = info['source']
    if stat['size'] != source['size']:
        raise WavCacheError(f'{filename} has changed since it was prepared. '
                            f'{fix}')
    if stat['mtime_ns'] != source['mtime_ns']:
        if not (check_sha256 and file_sha256(filename) == source['sha256']):
            raise WavCacheError(f'{filename} has changed since it was '
                                f'prepared. {fix}')
        log.info('%s has a new modification time but the same content as '
                 'when it was prepared', filename)
    return _add_spectrum(filename, fs, info)


def load_prepared(filename, fs, preload=False):
    '''
    Load the prepared copy of `filename` for `fs`.

    Parameters
    ----------
    preload : bool
        If True, read the samples into memory. Otherwise they are
        memory-mapped (read from disk, through the operating system's cache,
        as they are played).

    Returns
    -------
    samples : array
        Resampled samples (float32), unscaled.
    info : dict
        Contents of the sidecar (see `prepare_wav`).
    '''
    info = load_prepared_info(filename, fs)
    npy_path, _ = cache_paths(filename, fs)
    samples = np.load(npy_path, mmap_mode=None if preload else 'r')
    if samples.shape != (info['n_samples'],):
        raise WavCacheError(f'The prepared copy of {filename} is incomplete. '
                            f'Run: {prepare_command(filename, fs)}')
    return samples, info


def file_rms(info, active=False):
    '''
    RMS of a prepared file from its sidecar, over all samples or (if
    `active`) only the active ones.
    '''
    return pooled_rms([info], active)


def pooled_rms(infos, active=False):
    '''
    RMS of several prepared files pooled together (as if concatenated), from
    their sidecars.

    For the active RMS, the files must have been prepared with the same
    frame duration and silence threshold.
    '''
    if active:
        settings = {(i['active']['frame_duration'], i['active']['threshold'])
                    for i in infos}
        if len(settings) > 1:
            names = ', '.join(i['source']['name'] for i in infos)
            raise WavCacheError('The files were prepared with different '
                                'settings for the active RMS (frame duration, '
                                f'silence threshold): {sorted(settings)}. '
                                f'Prepare them again together: {names}')
        sum_sq = sum(i['active']['sum_sq'] for i in infos)
        n = sum(i['active']['n'] for i in infos)
    else:
        sum_sq = sum(i['sum_sq'] for i in infos)
        n = sum(i['n_samples'] for i in infos)
    if n == 0 or sum_sq == 0:
        raise WavCacheError('Cannot normalize by RMS: the files are silent')
    return float(np.sqrt(sum_sq / n))


def file_spectrum(info):
    '''
    Power spectrum of a prepared file from its sidecar, as (frequency,
    power) arrays (see `spectrum_stats`).
    '''
    return pooled_spectrum([info])


def pooled_spectrum(infos):
    '''
    Power spectrum of several prepared files pooled together (as if
    concatenated), from their sidecars, as (frequency, power) arrays.

    The files must have been prepared for the same sampling rate (so their
    bands are the same).
    '''
    frequencies = {tuple(i['spectrum']['frequency']) for i in infos}
    if len(frequencies) > 1:
        names = ', '.join(i['source']['name'] for i in infos)
        raise WavCacheError('The spectra of the files are in different bands '
                            f'(prepared for different rates?): {names}')
    frequency = np.array(infos[0]['spectrum']['frequency'])
    power = np.sum([i['spectrum']['power'] for i in infos], axis=0)
    return frequency, power


def expand_paths(paths, filename_column='filename'):
    '''
    Sound files named by `paths`: the files themselves, folders (every wav
    and FLAC file in them) or CSV playlists (the files in their `filename_column`, relative
    to the playlist's folder unless absolute).
    '''
    import pandas as pd
    result = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            result.extend(sorted(f for f in path.iterdir()
                                 if f.suffix.lower() in EXTENSIONS))
        elif path.suffix.lower() == '.csv':
            playlist = pd.read_csv(path)
            for f in playlist[filename_column].unique():
                f = Path(f)
                result.append(f if f.is_absolute() else path.parent / f)
        else:
            result.append(path)
    # Unique, in order.
    return list(dict.fromkeys(result))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog=COMMAND,
        description='Resample wav and FLAC files to the output sampling rate ahead of '
        'time so long files can be played without a slow start.')
    parser.add_argument('paths', nargs='+', help='Wav or FLAC files, folders '
                        'of them or CSV playlists (with a "filename" column)')
    parser.add_argument('--fs', type=float, required=True,
                        help='Sampling rate (Hz) of the output')
    parser.add_argument('--frame-duration', type=float,
                        default=DEFAULT_FRAME_DURATION,
                        help='Frame duration (s) for the active RMS '
                        '(default: %(default)s)')
    parser.add_argument('--silence-threshold', type=float,
                        default=DEFAULT_SILENCE_THRESHOLD,
                        help='Frames more than this many dB below the '
                        f'{ACTIVE_REFERENCE_PERCENTILE}th percentile frame '
                        'are left out of the active RMS (default: '
                        '%(default)s)')
    parser.add_argument('--force', action='store_true',
                        help='Prepare files again even if up to date')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(message)s')
    filenames = expand_paths(args.paths)
    if not filenames:
        parser.error('No wav or FLAC files found')
    for filename in filenames:
        info = prepare_wav(filename, args.fs, args.frame_duration,
                           args.silence_threshold, args.force)
        duration = info['n_samples'] / info['fs']
        print(f'{filename}: {duration:.1f} s, '
              f'RMS {file_rms(info):.4g}, '
              f'active RMS {file_rms(info, active=True):.4g}')


if __name__ == '__main__':
    main()
