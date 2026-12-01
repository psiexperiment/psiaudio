import copy
import json
import os

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import signal
from scipy.io import wavfile

from psiaudio import calibration, stim, util, wav_cache
from psiaudio.queue import FIFOSignalQueue


def write_wav(path, samples, fs):
    wavfile.write(path, fs, samples)
    return path


@pytest.fixture
def speech_like(tmp_path):
    '''
    1 s of noise bursts separated by silence at 8 kHz.
    '''
    fs = 8000
    rng = np.random.default_rng(0)
    x = np.zeros(fs, dtype=np.float32)
    x[1000:3000] = rng.normal(scale=0.1, size=2000)
    x[5000:7000] = rng.normal(scale=0.2, size=2000)
    return write_wav(tmp_path / 'speech.wav', x, fs), x, fs


@pytest.mark.parametrize('fs_in, fs_out', [
    (8000, 8000),
    (8000, 20000),
    (44100, 100000),
    (48000, 97656.25),
    (20000, 8000),
])
def test_resample_chunked_matches_whole(fs_in, fs_out):
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    up, down = wav_cache.resample_ratio(fs_in, fs_out)
    expected = signal.resample_poly(x, up, down) if up != down else x
    result = np.full(len(expected), np.nan)

    def write(offset, y):
        result[offset:offset + len(y)] = y

    # Blocks much smaller than the signal so there are many boundaries.
    n = wav_cache.resample_chunked(x, fs_in, fs_out, write, chunk_samples=700)
    assert n == len(expected)
    assert_allclose(result, expected, atol=1e-10)


def test_resample_ratio_is_exact():
    assert wav_cache.resample_ratio(48000, 97656.25) == (3125, 1536)
    assert wav_cache.resample_ratio(44100, 100000) == (1000, 441)


def test_prepare_wav(speech_like):
    filename, x, fs = speech_like
    info = wav_cache.prepare_wav(filename, 16000, chunk_samples=1000)
    samples, loaded = wav_cache.load_prepared(filename, 16000)
    assert loaded == info
    assert samples.dtype == np.float32
    assert info['n_samples'] == 2 * len(x) == len(samples)
    assert info['source']['sha256'] == wav_cache.file_sha256(filename)
    expected = signal.resample_poly(x.astype(np.float64), 2, 1)
    assert_allclose(samples, expected, atol=1e-6)
    assert info['peak'] == pytest.approx(np.abs(samples).max(), rel=1e-6)
    assert wav_cache.file_rms(info) == pytest.approx(util.rms(expected),
                                                     rel=1e-5)


def test_active_rms_excludes_silence(speech_like):
    filename, x, fs = speech_like
    info = wav_cache.prepare_wav(filename, fs)
    active = x[np.abs(x) > 0]
    assert wav_cache.file_rms(info, active=True) == \
        pytest.approx(util.rms(active), rel=0.03)
    assert wav_cache.file_rms(info) < wav_cache.file_rms(info, active=True)


def test_active_stats_threshold():
    fs = 1000
    # Two 100 ms frames of level 1 and 0.01 (-40 dB): included at -50 dB,
    # left out at -30 dB.
    x = np.r_[np.ones(100), np.full(100, 0.01)]
    sum_sq, n = wav_cache.active_stats(x, fs, 0.1, -50)
    assert n == 200
    sum_sq, n = wav_cache.active_stats(x, fs, 0.1, -30)
    assert n == 100 and sum_sq == pytest.approx(100)


def test_active_stats_of_silence():
    assert wav_cache.active_stats(np.zeros(1000), 1000) == (0.0, 0)


def test_pooled_rms(tmp_path):
    a = write_wav(tmp_path / 'a.wav', np.full(1000, 0.1, np.float32), 1000)
    b = write_wav(tmp_path / 'b.wav', np.full(3000, 0.3, np.float32), 1000)
    infos = [wav_cache.prepare_wav(f, 1000) for f in (a, b)]
    expected = np.sqrt((1000 * 0.1**2 + 3000 * 0.3**2) / 4000)
    assert wav_cache.pooled_rms(infos) == pytest.approx(expected, rel=1e-6)
    assert wav_cache.pooled_rms(infos, active=True) == \
        pytest.approx(expected, rel=1e-6)


def test_pooled_rms_requires_same_active_settings(tmp_path):
    a = write_wav(tmp_path / 'a.wav', np.full(1000, 0.1, np.float32), 1000)
    b = write_wav(tmp_path / 'b.wav', np.full(1000, 0.3, np.float32), 1000)
    infos = [wav_cache.prepare_wav(a, 1000),
             wav_cache.prepare_wav(b, 1000, silence_threshold=-30)]
    wav_cache.pooled_rms(infos)
    with pytest.raises(wav_cache.WavCacheError, match='different settings'):
        wav_cache.pooled_rms(infos, active=True)


def test_missing_prepared_copy_names_command(speech_like):
    filename, x, fs = speech_like
    with pytest.raises(wav_cache.WavCacheError) as e:
        wav_cache.load_prepared(filename, 16000)
    assert 'psiaudio-prepare-wavs --fs 16000' in str(e.value)
    assert str(filename) in str(e.value)


def test_changed_source_is_refused(speech_like):
    filename, x, fs = speech_like
    wav_cache.prepare_wav(filename, fs)
    write_wav(filename, np.r_[x, x], fs)
    with pytest.raises(wav_cache.WavCacheError, match='has changed'):
        wav_cache.load_prepared(filename, fs)


def test_touched_source_with_same_content_is_accepted(speech_like):
    filename, x, fs = speech_like
    info = wav_cache.prepare_wav(filename, fs)
    st = filename.stat()
    os.utime(filename, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    wav_cache.load_prepared(filename, fs)
    with pytest.raises(wav_cache.WavCacheError, match='has changed'):
        wav_cache.load_prepared_info(filename, fs, check_sha256=False)


def test_old_format_is_refused(speech_like):
    filename, x, fs = speech_like
    wav_cache.prepare_wav(filename, fs)
    _, json_path = wav_cache.cache_paths(filename, fs)
    info = json.loads(json_path.read_text())
    info['version'] = 0
    json_path.write_text(json.dumps(info))
    with pytest.raises(wav_cache.WavCacheError, match='old format'):
        wav_cache.load_prepared(filename, fs)


def test_prepare_skips_up_to_date_copy(speech_like):
    filename, x, fs = speech_like
    first = wav_cache.prepare_wav(filename, fs)
    assert wav_cache.prepare_wav(filename, fs) == first
    # New settings for the active RMS prepare it again.
    redone = wav_cache.prepare_wav(filename, fs, silence_threshold=-20)
    assert redone['active']['threshold'] == -20
    assert redone['created'] != first['created'] or \
        redone['active'] != first['active']


def test_prepare_refuses_stereo(tmp_path):
    filename = write_wav(tmp_path / 's.wav', np.zeros((100, 2), np.float32),
                         1000)
    with pytest.raises(ValueError, match='mono'):
        wav_cache.prepare_wav(filename, 1000)


def test_prepare_converts_int16_without_legacy_offset(tmp_path):
    samples = np.array([0, 16384, -32768] * 100, dtype=np.int16)
    filename = write_wav(tmp_path / 'i.wav', samples, 1000)
    wav_cache.prepare_wav(filename, 1000)
    prepared, _ = wav_cache.load_prepared(filename, 1000)
    assert_allclose(prepared[:3], [0, 0.5, -1])


def write_flac(path, samples, fs):
    soundfile = pytest.importorskip('soundfile')
    soundfile.write(path, samples, fs, subtype='PCM_16')
    return path


@pytest.mark.parametrize('chunk_samples', [2**22, 1000])
def test_prepare_flac_matches_wav(tmp_path, chunk_samples):
    # The same int16 samples as FLAC and wav give the same prepared copy.
    rng = np.random.default_rng(1)
    samples = (rng.normal(scale=3000, size=16000)).astype(np.int16)
    wav = write_wav(tmp_path / 'a.wav', samples, 16000)
    flac = write_flac(tmp_path / 'a.flac', samples, 16000)
    wav_info = wav_cache.prepare_wav(wav, 44100, chunk_samples=chunk_samples)
    flac_info = wav_cache.prepare_wav(flac, 44100, chunk_samples=chunk_samples)
    assert flac_info['wav_fs'] == 16000
    assert flac_info['n_samples'] == wav_info['n_samples']
    assert flac_info['sum_sq'] == pytest.approx(wav_info['sum_sq'])
    wav_samples, _ = wav_cache.load_prepared(wav, 44100)
    flac_samples, _ = wav_cache.load_prepared(flac, 44100)
    assert_allclose(flac_samples, wav_samples, atol=1e-6)


def test_prepare_flac_refuses_stereo(tmp_path):
    filename = write_flac(tmp_path / 's.flac', np.zeros((100, 2)), 1000)
    with pytest.raises(ValueError, match='mono'):
        wav_cache.prepare_wav(filename, 1000)


def test_expand_paths_finds_flac(tmp_path):
    write_wav(tmp_path / 'a.wav', np.zeros(10, np.float32), 1000)
    write_flac(tmp_path / 'b.FLAC', np.zeros(10), 1000)
    (tmp_path / 'notes.txt').write_text('')
    assert wav_cache.expand_paths([tmp_path]) == [tmp_path / 'a.wav',
                                                  tmp_path / 'b.FLAC']


def test_cache_paths_keep_rate_and_name(tmp_path):
    npy, js = wav_cache.cache_paths(tmp_path / 'a.b.wav', 97656.25)
    assert npy.parent == tmp_path / wav_cache.CACHE_DIR
    assert npy.name == 'a.b.wav.97656.25Hz.npy'
    assert js.name == 'a.b.wav.97656.25Hz.json'
    assert wav_cache.cache_paths(tmp_path / 'a.wav', 100e3)[0].name == \
        'a.wav.100000Hz.npy'


def test_expand_paths(tmp_path):
    for name in ('a.wav', 'b.wav'):
        write_wav(tmp_path / name, np.zeros(10, np.float32), 1000)
    sub = tmp_path / 'sub'
    sub.mkdir()
    write_wav(sub / 'c.wav', np.zeros(10, np.float32), 1000)
    playlist = tmp_path / 'playlist.csv'
    playlist.write_text('filename,block\nsub/c.wav,1\nsub/c.wav,2\na.wav,2\n')
    result = wav_cache.expand_paths([tmp_path, playlist])
    assert result == [tmp_path / 'a.wav', tmp_path / 'b.wav',
                      tmp_path / 'sub/c.wav']


def test_main(speech_like, capsys):
    filename, x, fs = speech_like
    wav_cache.main(['--fs', '16000', str(filename.parent)])
    assert 'speech.wav' in capsys.readouterr().out
    wav_cache.load_prepared(filename, 16000)
