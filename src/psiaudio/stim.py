import logging
log = logging.getLogger(__name__)

import copy
from functools import partial, wraps
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from scipy.stats import rayleigh
from scipy.special import iv

from . import weighting
from . import util
from . import queue


def fast_cache(f):
    cache = {}
    kwd_marker = object()
    @wraps(f)
    def wrapper(*args, **kw):
        key = args + (kwd_marker,) + tuple(sorted(kw.items()))
        if key not in cache:
            cache[key] = f(*args, **kw)
        return cache[key]
    return wrapper


################################################################################
# Utilities
################################################################################
def impulse_response_l1(filter_fn, n):
    '''
    Sum of the absolute values of a filter's impulse response.

    A filter's output can never exceed its input's peak times this value, so
    it gives an upper bound on the peak of filtered noise.

    Parameters
    ----------
    filter_fn : callable
        Applies the filter (from rest) to the array it is given and returns
        the result.
    n : int
        Number of samples of the impulse response to sum. Must be long
        enough for an IIR filter's response to have decayed.

    Returns
    -------
    float
        Sum of absolute values of the impulse response.
    '''
    impulse = np.zeros(n)
    impulse[0] = 1
    return float(np.abs(filter_fn(impulse)).sum())


def apply_max_correction(sf, max_correction):
    """
    Apply a maximum correction limit to the requested calibration scale factor.

    Parameters
    ----------
    sf : array_like
        Scale factors to correct.
    max_correction : float
        Maximum allowed correction in dB relative to the mean correction.

    Returns
    -------
    array_like
        Clipped scaling factors.
    """
    db = util.db(sf)
    db_mean = np.mean(db)
    db_min = db_mean - max_correction
    db_max = db_mean + max_correction
    return util.dbi(np.clip(db, db_min, db_max))


def apply_weighting(freq, sf, weighting_type):
    """
    Apply acoustic weighting to scaling factors.

    Parameters
    ----------
    freq : array_like
        Frequencies corresponding to scaling factors.
    sf : array_like
        Scaling factors.
    weighting_type : str
        Type of weighting, e.g., 'A', 'C', etc.

    Returns
    -------
    array_like
        Weighted scaling factors.
    """
    weights = weighting.load(freq, weighting_type)
    return sf * util.dbi(weights)


################################################################################
# Base classes
################################################################################
class Waveform:
    """
    Base class for waveform generation.
    """

    def reset(self):
        """Reset the generator to its initial state."""
        raise NotImplementedError

    def next(self, samples):
        """
        Generate the next segment of the waveform.

        Parameters
        ----------
        samples : int
            Number of samples to generate.

        Returns
        -------
        ndarray
            Generated samples.
        """
        raise NotImplementedError

    def n_samples_remaining(self):
        """
        Get the number of samples remaining.

        Returns
        -------
        float or int
            Number of samples remaining, or np.inf if continuous.
        """
        raise NotImplementedError

    def n_samples(self):
        """
        Get total number of samples the waveform will generate.

        Returns
        -------
        float or int
            Total samples, or np.inf if continuous.
        """
        raise NotImplementedError

    def get_samples_remaining(self):
        """Get all remaining samples."""
        samples = self.n_samples_remaining()
        if samples == np.inf:
            raise ValueError('Waveform does not have a finite duration')
        return self.next(samples)

    def get_duration(self):
        """Get total duration of the waveform in seconds."""
        raise NotImplementedError

    def is_complete(self):
        """Check if generation is complete."""
        raise NotImplementedError

    def max_amplitude(self):
        """
        Get the largest absolute value the waveform reaches.

        Used, e.g., to check that a stimulus fits within the range of the
        output it will be played on before it is played.

        Subclasses override this with a closed-form value whenever there is
        one: exact for deterministic waveforms (e.g., a tone), and an upper
        bound for filtered noise, whose exact peak depends on the random
        samples (the bound is the peak of the unfiltered noise times the sum
        of the absolute values of the filter's impulse response).

        This default, used only when there is no closed form, generates the
        entire waveform and measures it, so it is exact. The waveform is
        reset before and after, so call it before playback begins, not
        partway through.

        Returns
        -------
        float
            Peak absolute amplitude.

        Raises
        ------
        ValueError
            If the waveform has an infinite duration (e.g., a continuous noise
            that is not gated), since it cannot be generated in full.
        """
        self.reset()
        try:
            waveform = self.get_samples_remaining()
        finally:
            self.reset()
        if waveform.size == 0:
            return 0.0
        return float(np.abs(waveform).max())


class ContinuousWaveform(Waveform):
    """
    Waveform of infinite duration.
    """

    def n_samples_remaining(self):
        return np.inf

    def n_samples(self):
        return np.inf

    def get_duration(self):
        return np.inf

    def is_complete(self):
        return False


class FixedWaveform(Waveform):
    """
    Pre-generated waveform returned in segments.

    Parameters
    ----------
    fs : float
        Sampling rate.
    waveform : ndarray
        The full pre-generated waveform.
    """

    def __init__(self, fs, waveform):
        self.fs = fs
        self.waveform = waveform
        self.reset()

    def reset(self):
        self.offset = 0
        self.complete = False

    def next(self, samples):
        samples = int(samples)
        waveform = self.waveform[self.offset:self.offset+samples]
        waveform_samples = waveform.shape[-1]
        if waveform_samples < samples:
            padding = samples-waveform_samples
            pad = np.zeros(padding)
            waveform = np.concatenate((waveform, pad), axis=-1)
        self.offset += samples
        return waveform

    def n_samples_remaining(self):
        remaining = len(self.waveform)-self.offset
        return np.clip(remaining, 0, np.inf)

    def n_samples(self):
        return len(self.waveform)

    def get_duration(self):
        return len(self.waveform)/self.fs

    def is_complete(self):
        return self.offset >= len(self.waveform)

    def max_amplitude(self):
        return np.abs(self.waveform).max()


class Carrier(Waveform):
    '''
    A continuous waveform
    '''

    def get_duration(self):
        return np.inf

    def n_samples_remaining(self):
        return np.inf

    def is_complete(self):
        return False


class Transform(Waveform):
    '''
    Modifies an input waveform
    '''
    def get_duration(self):
        return self.input_factory.get_duration()

    def n_samples_remaining(self):
        return self.input_factory.n_samples_remaining()

    def is_complete(self):
        return self.input_factory.is_complete()

    def reset(self):
        self.offset = 0
        self.input_factory.reset()

    def next(self, samples):
        waveform = self.input_factory.next(samples)
        waveform = self.transform(waveform)
        self.offset += len(waveform)
        return waveform

    def transform(self, samples):
        raise NotImplementedError


class Modulator(Transform):
    '''
    Modulates an input waveform
    '''
    def transform(self, waveform):
        samples = len(waveform)
        return self.env(samples) * waveform

    def env(self, samples):
        raise NotImplementedError


class GateFactory(Modulator):

    def __init__(self, fs, start_time, duration, input_factory):
        vars(self).update(locals())
        self.start_samples = int(round(start_time * fs))
        self.duration_samples = int(round(self.duration * fs))
        self.total_samples = self.start_samples + self.duration_samples
        self.reset()

    def get_duration(self):
        return self.start_time + self.duration

    def n_samples_remaining(self):
        return max(self.total_samples - self.offset, 0)

    def n_samples(self):
        return self.total_samples

    def is_complete(self):
        return self.offset >= self.total_samples

    def next(self, samples):
        token = self.input_factory.next(samples)
        lb = self.start_samples - self.offset
        ub = lb + self.duration_samples
        # Zero everything before the gate opens and after it closes. Both
        # bounds are clipped at 0 so that a block requested entirely after
        # the gate has closed (ub <= 0) is silenced too.
        token[:max(lb, 0)] = 0
        token[max(ub, 0):] = 0
        self.offset += samples
        return token

    def max_amplitude(self):
        # The gate only ever zeroes the input, so it never makes it larger.
        return self.input_factory.max_amplitude()


################################################################################
# Gated envelopes
################################################################################
@fast_cache
def envelope(window, fs, duration, rise_time=None, offset=0, start_time=0,
             samples='auto', transform=None):
    '''
    Generates envelope. Can handle generating fragments (i.e.,
    incomplete sections of the waveform).

    Parameters
    ----------
    window : {'cosine-squared', etc.}
        Name of window
    fs : float
        Sampling rate
    duration : float
        Duration of envelope (from rise onset to rise offset)
    rise_time : {None, float}
        Rise time of envelope. If None, then there is no plateau/steady-state
        portion of the envelope. See notes for special-case handling.
    offset : int
        Offset to begin generating waveform at (in samples relative to start)
    start_time : float
        Start time of envelope
    samples : int
        Number of samples to generate for envelope.
    transform : callable
        Callable that can transform the resulting envelope into the desired
        units.


    Notes
    -----
    For gaussian envelopes, the standard deviation is set to 1/8 of the total
    width (onset to offset) of the envelope.
    '''
    i_env_lb = int(round(start_time * fs))
    i_duration = int(round(duration * fs))
    i_env_ub = i_env_lb + i_duration

    if samples == 'auto':
        samples = i_env_lb + i_duration

    if rise_time is None:
        i_rise_time = int(np.floor(i_duration / 2))
        rise_time = i_rise_time / fs
    else:
        i_rise_time = int(round(rise_time * fs))

    if i_duration < (i_rise_time * 2):
        m = f'Rise time ({rise_time}s) longer than envelope duration ({duration}s), ' \
            f'cannot fit 2x{i_rise_time} samples needed for rise/fall in {i_duration} samples.'
        raise ValueError(m)

    if window == 'cosine-squared':
        ramp = cos2ramp(2 * i_rise_time)
    elif window == 'gaussian':
        ramp = signal.windows.gaussian(2 * i_rise_time, i_rise_time / 4)
    else:
        ramp = getattr(signal.windows, window)(2 * i_rise_time)

    # Maximum number of steady state samples possible to return. If it exceeds
    # samples, clip it.
    n_ss_max = i_duration - 2 * i_rise_time

    def get_i(offset, i_start):
        return max(offset - i_start, 0)

    def get_n(i_max, offset, i_start, max_n):
        return np.clip(i_max - (offset - i_start), 0, min(i_max, max_n))

    n_null_pre = get_n(i_env_lb, offset, 0, samples)
    samples -= n_null_pre

    i_onset = get_i(offset, i_env_lb)
    n_onset = get_n(i_rise_time, offset, i_env_lb, samples)
    samples -= n_onset

    n_ss = get_n(n_ss_max, offset, i_env_lb + i_rise_time, samples)
    samples -= n_ss

    i_offset = get_i(offset, i_env_ub - i_rise_time)
    n_offset = get_n(i_rise_time, offset, i_env_ub - i_rise_time, samples)
    samples -= n_offset

    n_null_post = samples

    env = np.concatenate((
        np.zeros(n_null_pre),
        ramp[i_onset:i_onset+n_onset],
        np.ones(n_ss),
        ramp[i_rise_time+i_offset:i_rise_time+i_offset+n_offset],
        np.zeros(n_null_post),
    ), axis=-1)
    if transform is not None:
        env = transform(env)
    return env


def cos2ramp(m):
    return np.sin(np.pi * np.arange(m) / m)**2


@fast_cache
def cos2envelope(fs, duration, rise_time, offset=0, start_time=0,
                 samples='auto'):
    return envelope('cosine-squared', fs, duration, rise_time, offset,
                    start_time, samples)


class EnvelopeFactory(GateFactory):

    def __init__(self, envelope, fs, duration, rise_time, input_factory,
                 start_time=0, transform=None):
        self.rise_time = rise_time
        self.envelope = envelope
        self.transform = transform
        super().__init__(fs, start_time, duration, input_factory)

    def next(self, samples):
        token = self.input_factory.next(samples)
        env = envelope(window=self.envelope, fs=self.fs,
                       duration=self.duration, rise_time=self.rise_time,
                       offset=self.offset, start_time=self.start_time,
                       samples=samples, transform=self.transform)
        waveform = env*token
        self.offset += samples
        return waveform

    def max_amplitude(self):
        # The windows peak at 1, so the envelope never makes the input larger
        # -- unless a transform reshapes it, in which case there is no closed
        # form and the (finite) waveform is measured instead.
        if self.transform is None:
            return self.input_factory.max_amplitude()
        return Waveform.max_amplitude(self)


class Cos2EnvelopeFactory(EnvelopeFactory):

    def __init__(self, fs, duration, rise_time, input_factory,
                 start_time=0):
        super().__init__('cosine-squared', fs, duration, rise_time,
                         input_factory, start_time)


################################################################################
# SAM envelope
################################################################################
def sam_eq_power(depth):
    return 1 / np.sqrt(3/8*depth**2-depth+1)


def sam_eq_phase(depth, direction='positive'):
    if direction not in ('positive', 'negative'):
        raise ValueError('Unsupported direction')

    # Short-circuit to avoid division by zero error
    if depth == 0:
        return 0

    power = sam_eq_power(depth)
    z = 2 / depth * (1 / power - 1 + depth / 2)
    phi = np.arccos(z)
    return 2.0*np.pi-phi if direction == 'positive' else phi


def _sam_envelope(offset, samples, fs, depth, fm, delay, eq_phase, eq_power):
    delay_n = np.clip(int(delay*fs)-offset, 0, samples)
    delay_n = int(np.round(delay_n))
    sam_n = samples-delay_n

    sam_offset = offset-delay_n
    t = np.arange(sam_n, dtype=np.double) / fs
    sam_envelope = depth/2*np.cos(2*np.pi*fm*t+eq_phase)+1-depth/2

    # Ensure that we scale the waveform so that the total power remains equal
    # to that of an unmodulated token.
    sam_envelope *= eq_power

    delay_envelope = np.ones(delay_n)
    return np.concatenate((delay_envelope, sam_envelope))


@fast_cache
def sam_envelope(offset, samples, fs, depth, fm, delay, equalize):
    if equalize:
        eq_phase = sam_eq_phase(depth, 'positive')
        eq_power = sam_eq_power(depth)
    else:
        # No phase shift, and no change in overall power (a scaling factor
        # of 1, not 0, which would silence the waveform).
        eq_phase = 0
        eq_power = 1
    return _sam_envelope(offset, samples, fs, depth, fm, delay, eq_phase,
                         eq_power)


class SAMEnvelopeFactory(Modulator):

    def __init__(self, fs, depth, fm, delay, direction, input_factory,
                 onset_method='ss_transition'):
        vars(self).update(locals())
        if onset_method == 'ss_transition':
            # This assumes that we are trying to transition from a steady-state
            # noise. The overall level and starting phase will be adjusted such
            # that we get a smooth transition from a "flat" envelope to a
            # modulated envelope with no level cue.
            self.eq_phase = sam_eq_phase(depth, direction)
            self.eq_power = sam_eq_power(depth)
        elif onset_method == 'silence_transition':
            # This assumes that the transition is from silence. Since the
            # envelope has a DC offset, we need to shift phase by a full half
            # cycle to get to the minima.
            self.eq_phase = np.pi
            self.eq_power = sam_eq_power(depth)
        else:
            raise ValueError(f'Unrecognized onset method: "{onset_method}"')

        self.reset()

    def env(self, samples):
        return _sam_envelope(self.offset, samples, self.fs, self.depth,
                             self.fm, self.delay, self.eq_phase, self.eq_power)

    def max_amplitude(self):
        # The modulated part of the envelope peaks at `eq_power` and the
        # delay before it is 1.
        return self.input_factory.max_amplitude() * max(self.eq_power, 1)


################################################################################
# Square wave envelope
################################################################################
def square_wave(fs, offset, samples, depth, fm, duty_cycle, alpha=0):
    '''
    Create a square wave envelope that is optionally modified as a Tukey
    (tapered cosine) to minimize offsets.

    Parameters
    ----------
    {fs}
    {offset}
    {samples}
    depth : float
        Modulation depth of window in range (0, 1)
    fm : float
        Modulation frequency
    duty_cycle : float
        Duty cycle of square wave (i.e., fraction of "on" portion)
    alpha : float
        Shape parameter of the Tukey window. See `scipy.signal.windows.tukey`
        for more details.
    '''
    fm_samples = fs / fm
    duty_samples = int(round(duty_cycle * fm_samples))

    tukey_env = signal.windows.tukey(duty_samples, alpha) * depth + (1 - depth)

    # Now, pre-fill the array with the minimum modulation depth
    env = np.full(samples, 1-depth, dtype=np.double)

    # Calculate start sample of first "on" portion that we will see in the
    # signal given the offset. We subtract offset so that `fm_start` is
    # referenced to the beginning of the offset array.
    fm_start = fm_samples * (offset // fm_samples) - offset

    # Now, stride through the array
    while True:
    #for s in np.arange(fm_start, fm_start + samples, fm_samples):
        s = int(np.round(fm_start))
        if s < 0:
            n_remaining = duty_samples + s
            if n_remaining > 0:
                i = np.clip(n_remaining, 0, samples)
                env[:i] = tukey_env[-n_remaining:][:i]
        else:
            lb = np.clip(s, 0, samples)
            ub = np.clip(s + duty_samples, 0, samples)
            env[lb:ub] = tukey_env[:ub-lb]

        fm_start += fm_samples
        if fm_start > samples:
            break

    return env


class SquareWaveEnvelopeFactory(Modulator):

    def __init__(self, fs, depth, fm, duty_cycle, calibration, input_factory,
                 alpha=0):
        vars(self).update(locals())
        self.reset()

    def env(self, samples):
        return square_wave(self.fs, self.offset, samples, self.depth, self.fm,
                           self.duty_cycle, self.alpha)

    def max_amplitude(self):
        return self.input_factory.max_amplitude()


################################################################################
# Broadband noise
################################################################################
class BroadbandNoiseFactory(Carrier):
    '''
    Factory for generating continuous broadband noise
    '''
    def __init__(self, fs, level, seed=1, equalize=False, polarity=1, calibration=None):
        vars(self).update(locals())

        if equalize:
            raise ValueError('Equalization of broadband noise not implemented')

        if calibration is None:
            self.sf = level
        else:
            self.sf = calibration.get_mean_sf(0, fs, level)

        # The RMS value of noise drawn from a uniform distribution is
        # amplitude/sqrt(3). By setting the low and high to sqrt(3) and
        # multiplying by the scaling factors, we can ensure that the noise is
        # initially generated with the desired RMS. Correcting after generating
        # the noise (e.g., by dividing by the RMS of the generated sample) is
        # problematic due to the random nature of the noise itself. To the
        # extent possible, psiaudio expects reproducibility regardless of the
        # number of samples the noise is segmented into.
        self.low = -np.sqrt(3) * self.sf
        self.high = np.sqrt(3) * self.sf

        self.reset()

    def reset(self):
        self.state = np.random.RandomState(self.seed)

    def next(self, samples):
        return self.polarity * self.state.uniform(low=self.low, high=self.high, size=samples)

    def max_amplitude(self):
        # Unfiltered uniform noise never exceeds the bounds it is drawn from.
        return self.high * abs(self.polarity)


def broadband_noise(fs, level, duration, seed=1, equalize=False, polarity=1,
                    calibration=None):
    kwargs = locals()
    kwargs.pop('duration')
    factory = BroadbandNoiseFactory(**kwargs)
    samples = int(round(duration * fs))
    return factory.next(samples)


################################################################################
# Notch noise
################################################################################
class NotchFilterFactory(Transform):
    '''
    Factory for applying notch filter to a continuous input

    This was written to generate stimuli similar to that used by the
    Intelligent Hearing Systems notch noise feature where the Q factor is set
    to 1.33 by default.
    '''
    def __init__(self, fs, notch_frequency, q, input_factory):
        vars(self).update(locals())
        self.b, self.a = signal.iirnotch(notch_frequency, q, fs)
        self.reset()

    def reset(self):
        super().reset()
        self.zi = signal.lfilter_zi(self.b, self.a)

    def transform(self, samples):
        samples, self.zi = signal.lfilter(self.b, self.a, samples, zi=self.zi)
        return samples

    def max_amplitude(self):
        # Upper bound (see `impulse_response_l1`). One second is ample for
        # the notch's response to decay.
        l1 = impulse_response_l1(
            lambda x: signal.lfilter(self.b, self.a, x), int(np.ceil(self.fs)))
        return self.input_factory.max_amplitude() * l1


def notch_noise(fs, notch_frequency, q, level, duration, seed=1,
                equalize=False, polarity=1, calibration=None):
    noise_factory = BroadbandNoiseFactory(fs=fs, level=level, seed=seed,
                                          equalize=equalize, polarity=polarity,
                                          calibration=calibration)
    factory = NotchFilterFactory(fs=fs, notch_frequency=notch_frequency, q=q,
                                 input_factory=noise_factory)
    samples = int(round(duration * fs))
    return factory.next(samples)


################################################################################
# Bandlimited noise
################################################################################
@fast_cache
def _calculate_bandlimited_noise_filter(fs, fl, fh, fls, fhs,
                                        passband_attenuation,
                                        stopband_attenuation,
                                        use_sos=False):
    Wp = np.array([fl, fh])/(0.5*fs)
    Ws = np.array([fls, fhs])/(0.5*fs)
    if use_sos:
        sos = signal.iirdesign(Wp, Ws, passband_attenuation, stopband_attenuation,
                               output='sos')
        zi = signal.sosfilt_zi(sos)
        return sos, zi
    else:
        b, a = signal.iirdesign(Wp, Ws, passband_attenuation, stopband_attenuation)
        if np.any(np.abs(np.roots(a)) >= 1):
            raise ValueError('Unstable filter coefficients')
        zi = signal.lfilter_zi(b, a)
        return b, a, zi


@fast_cache
def _calculate_bandlimited_noise_iir(fs, calibration, fl, fh):
    duration = 2.0/fl
    iir = calibration.get_iir(fs, fl, fh, duration)
    zi = signal.lfilter_zi(iir, [1])
    return iir, zi


class BandlimitedNoiseFactory(Carrier):
    '''
    Factory for generating continuous bandlimited noise using IIR filters.
    Equalization requires a calibration that was generated using Golay.

    See BandlimitedFIRNoiseFactory as an alternative.
    '''
    def __init__(self, fs, seed, level, fl, fh, filter_rolloff,
                 passband_attenuation, stopband_attenuation, equalize=False,
                 polarity=1, calibration=None, discard_initial_samples=True,
                 use_sos=False):

        self.fs = fs
        self.level = level
        self.seed = seed
        self.calibration = calibration
        self.filter_rolloff = filter_rolloff
        self.passband_attenuation = passband_attenuation
        self.stopband_attenuation = stopband_attenuation
        self.equalize = equalize
        self.polarity = polarity
        self.calibration = calibration
        self.fl = fl
        self.fh = fh
        self.discard_initial_samples = discard_initial_samples
        self.use_sos = use_sos

        # Calculate the scaling factor for the noise
        pass_bandwidth = fh-fl
        if calibration is None:
            self.sf = level
        else:
            self.sf = calibration.get_mean_sf(fl, fh, level)

        # This was copied from the EPL CFTS. Need to figure out how this
        # equation works so we can document this better. But it works as
        # intended to scale the noise back to RMS=1.
        self.filter_sf = 1.0 / np.sqrt(pass_bandwidth * 2 / fs)

        # The RMS value of noise drawn from a uniform distribution is
        # amplitude/sqrt(3). By setting the low and high to sqrt(3) and
        # multiplying by the scaling factors, we can ensure that the noise is
        # initially generated with the desired RMS.
        self.low = -np.sqrt(3) * self.filter_sf * self.sf
        self.high = np.sqrt(3) * self.filter_sf * self.sf

        # Calculate the stop bandwidth as octaves above and below the passband.
        # Precompute the filter settings.
        fls, fhs = fl*(2**-filter_rolloff), fh*(2**filter_rolloff)
        if use_sos:
            self.sos, self.initial_bp_zi = \
                _calculate_bandlimited_noise_filter(fs, fl, fh, fls, fhs,
                                                    passband_attenuation,
                                                    stopband_attenuation,
                                                    use_sos=True)
        else:
            self.b, self.a, self.initial_bp_zi = \
                _calculate_bandlimited_noise_filter(fs, fl, fh, fls, fhs,
                                                    passband_attenuation,
                                                    stopband_attenuation)

        # Calculate the IIR filter if we are equalizing the noise.
        if equalize:
            self.iir, self.initial_iir_zi = \
                calibration.make_eq_filter(fs, fl, fh, target_level=None)
        else:
            self.iir = self.initial_iir_zi = None

        self.reset()

    def reset(self):
        self.state = np.random.RandomState(self.seed)
        self.iir_zi = self.initial_iir_zi
        self.bp_zi = self.initial_bp_zi
        self.next(int(np.ceil(self.fs)))

    def next(self, samples):
        waveform = self.state.uniform(low=self.low, high=self.high, size=samples)
        if self.equalize:
            waveform, self.iir_zi = signal.lfilter(self.iir, [1], waveform, zi=self.iir_zi)
        if self.use_sos:
            waveform, self.bp_zi = signal.sosfilt(self.sos, waveform, zi=self.bp_zi)
        else:
            waveform, self.bp_zi = signal.lfilter(self.b, self.a, waveform, zi=self.bp_zi)
        return waveform * self.polarity

    def _filter(self, waveform):
        # The same filters `next` applies, starting from rest.
        if self.equalize:
            waveform = signal.lfilter(self.iir, [1], waveform)
        if self.use_sos:
            return signal.sosfilt(self.sos, waveform)
        return signal.lfilter(self.b, self.a, waveform)

    def max_amplitude(self):
        # Upper bound (see `impulse_response_l1`): uniform noise in +/- `high`
        # through the equalization and band-pass filters. One second covers
        # the band-pass filter's response for any band this is used with.
        l1 = impulse_response_l1(self._filter, int(np.ceil(self.fs)))
        return self.high * l1 * abs(self.polarity)


def bandlimited_noise(fs, level, fl, fh, duration=None, filter_rolloff=1,
                      passband_attenuation=1, stopband_attenuation=80,
                      equalize=False, polarity=1, seed=1, samples='auto',
                      calibration=None, use_sos=False):

    args = locals()
    args.pop('duration')
    args.pop('samples')

    if samples == 'auto':
        if duration is None:
            raise ValueError('Must provide either duration or samples')
        samples = int(round(duration * fs))
    elif duration is not None:
        raise ValueError('Cannot specify duration if samples is provided')

    factory = BandlimitedNoiseFactory(**args)
    return factory.next(samples)


################################################################################
# Bandlimited FIR noise factory
################################################################################
class BandlimitedFIRNoiseFactory(Carrier):
    '''
    Factory for generating continuous shaped noise using FIR filters.

    This is similar to shaped noise, but with simpler inputs if all you want is
    bandlimited noise (i.e., no requirement to generate the dictionary of
    gains).

    Parameters
    ----------
    fs : float
        Sampling rate of stimuli
    fl : float
        Lower frequency of noise band
    fh : float
        Upper frequency of noise band
    level : float
        Noise level
    ntaps : int
        Number of taps to use for FIR filter. The default generally works well.
    window : string
        Any valid window name offered by scipy. This is passed to firwin2.
    polarity : int
        Can be used to invert the polarity
    seed : {None, int}
        Set the seed if you want to generate frozen, reproducible noise.
    max_correction : float
        Maximum amount to adjust noise when equalizing based on speaker
        calibration. Over-correcting the noise may lead to some very large
        amplitudes and limit the range of possible stimulus levels. If noise is
        not equalized, this setting is ignored.
    equalize : bool
        Equalize the noise based on the calibration to generate spectrally flat
        noise?
    calibration : instance of psiaudio.calibration.BaseCalibration
        Used to generate the appropriate noise amplitude (and equalize the
        noise if requested).
    legacy_level : bool
        If False (the default), the noise is scaled so that its overall level
        through `calibration`, summed over the filter's passband and skirts
        (`fl / 1.1` to `fh * 1.1`), is `level`. `equalize`, `max_correction`
        and `audiogram_weighting` only shape the spectrum; the overall level
        stays at `level` whatever the shape, and however much the calibration
        varies within the band.

        If True, the noise is scaled as it was before this option was added,
        to reproduce stimuli made then. Each frequency's gain is the
        calibration's scale factor for a tone at `level`, and the overall
        level follows from that, which misses `level` two ways:

        * It is quieter by about `10 * log10(2 * (fh - fl) / fs)` dB: the
          white noise that is filtered spreads its power from 0 to `fs / 2`,
          so only that fraction falls in the band.
        * Through a calibration with deep, narrow notches (e.g., a Golay
          calibration of a speaker in a reverberant space), it is several dB
          louder. With equalization, the FIR filter can't follow the notches,
          so the boosts meant to fill them spread across the band. Without
          it, `get_mean_sf` averages the scale factors' amplitude rather than
          their power.
    '''
    def __init__(self, fs, fl, fh, level, ntaps=1001, window='hann',
                 polarity=1, seed=None, max_correction=np.inf, equalize=False,
                 calibration=None, audiogram_weighting=None,
                 legacy_level=False):
        vars(self).update(locals())

        if calibration is None:
            raise NotImplemented

        # Calculate the gains for the shaped noise
        if equalize:
            freq = np.arange(fl, fh + 1)
            sf = calibration.get_sf(freq, level)
        else:
            freq = np.array([fl, fh])
            sf = calibration.get_mean_sf(fl, fh, level)
            sf = np.full_like(freq, fill_value=sf)

        if max_correction is not None and equalize:
            sf = apply_max_correction(sf, max_correction)

        if audiogram_weighting is not None:
            sf = apply_weighting(freq, sf, audiogram_weighting)

        freq = np.concatenate(([0, fl / 1.1], freq, [fh * 1.1, fs / 2]))
        sf = np.pad(sf, 2)

        self.taps = signal.firwin2(ntaps, freq=freq, gain=sf, window=window, fs=fs)
        self.initial_zi = signal.lfilter_zi(self.taps, [1])

        # The RMS value of noise drawn from a uniform distribution is
        # amplitude/sqrt(3). By setting the low and high to sqrt(3) and
        # multiplying by the scaling factors, we can ensure that the noise is
        # initially generated with the desired RMS.
        self.scale = np.sqrt(3)

        if legacy_level:
            self.level_correction = 1
        else:
            # Scale the unit-variance noise so that what the filter passes is
            # at `level` through the calibration.
            actual = fir_noise_level(self.taps, fs, calibration, fl / 1.1,
                                     fh * 1.1)
            self.level_correction = util.dbi(level - actual)
        self.scale *= self.level_correction

        self.reset()

    def max_amplitude(self):
        # The noise is uniform in +/- `scale` before filtering.
        return np.abs(self.taps).sum() * self.scale

    def reset(self):
        self.zi = self.initial_zi
        self.state = np.random.RandomState(self.seed)
        self.next(len(self.initial_zi + 1))

    def next(self, samples):
        waveform = self.state.uniform(low=-self.scale, high=self.scale, size=samples)
        waveform, self.zi = signal.lfilter(self.taps, [1], waveform, zi=self.zi)
        return waveform * self.polarity


def fir_noise_level(taps, fs, calibration, fl=0, fh=None):
    '''
    Level, in units of `calibration`, of unit-variance white noise filtered by
    the FIR filter `taps`, counting frequencies from `fl` to `fh` (Hz).

    The power the filter passes at each frequency is weighted by the
    calibration's sensitivity there and summed, so a calibration that varies
    within the band is accounted for exactly. Frequencies outside the
    calibrated range take the sensitivity at the nearest calibrated one.

    Parameters
    ----------
    taps : array
        FIR filter coefficients.
    fs : float
        Sampling rate (Hz).
    calibration : BaseCalibration
        Calibration giving the sensitivity at each frequency.
    fl, fh : float
        Frequency range to sum over. `fh` defaults to `fs / 2`.

    Returns
    -------
    level : float
        Level in dB (e.g., dB SPL for a calibration referenced to SPL).
    '''
    if fh is None:
        fh = fs / 2
    # Unit-variance white noise has a one-sided power density of 2 / fs. The
    # grid is no coarser than 1 Hz so narrow calibration notches are resolved.
    n = 2 ** int(np.ceil(np.log2(fs / 2)))
    freq, h = signal.freqz(taps, worN=n + 1, include_nyquist=True, fs=fs)
    m = (freq >= fl) & (freq <= min(fh, fs / 2))
    freq, h = freq[m], h[m]
    df = fs / 2 / n
    return calibration.get_spectrum_level(freq, (2 / fs) * np.abs(h) ** 2 * df)


def bandlimited_fir_noise(fs, level, fl, fh, duration, ntaps=10001,
                          window='hann', polarity=1, seed=1,
                          calibration=None, equalize=True,
                          legacy_level=False):
    '''
    Generate shaped noise using `scipy.signal.firwin2`.

    Parameters
    ----------
    fs : float
        Sampling rate
    level : float
        Level in units of calibration. If no calibration is provided, noise
        will be scaled such that `rms(noise) == level`.
    fl : float
        Lower bound of noise band (Hz).
    fh : float
        Upper bound of noise band (Hz).
    ntaps : int
        Number of taps to use for filter calculation. See
        `scipy.signal.firwin2` for hints on choosing a reasonable value.
    window : {string, (string, float), float, None}
        Window function to use. See `window` parameter of
        `scipy.signal.firwin2` for additional details on acceptable values.
    polarity : {-1, 1}
        Polarity of noise. Useful if you need to present two trials in inverted
        polarity to cancel out electrical artifacts.
    seed : int
        Seed to use for random number generator.
    calibration : {BaseCalibration, None}
        Instance of a `psiaudio.calibration.BaseCalibration` or subclass
        thereof. Used to determine scaling factor for noise amplitude.
    legacy_level : bool
        See `BandlimitedFIRNoiseFactory`.
    '''
    args = locals()
    args.pop('duration')
    factory = BandlimitedFIRNoiseFactory(**args)
    samples = int(round(duration * fs))
    return factory.next(samples)


################################################################################
# Shaped noise
################################################################################
def _calculate_firwin2_taps(gains, fs, window, ntaps):
    freqs = list(gains.keys())
    gains = util.dbi(list(gains.values()))
    taps = signal.firwin2(ntaps, freqs, gains, fs=fs, window=window)
    initial_zi = signal.lfilter_zi(taps, [1])
    return taps, initial_zi


class ShapedNoiseFactory(Carrier):
    '''
    Factory for generating continuous shaped noise using FIR filters.
    '''
    def __init__(self, fs, level, gains, ntaps=1001, window='hann',
                 polarity=1, seed=None, calibration=None):
        vars(self).update(locals())

        self.taps, self.initial_zi = _calculate_firwin2_taps(gains, fs, window, ntaps)
        self.sf = level if calibration is None else calibration.get_mean_sf(0, fs/2, level)

        # Calculate how much the filter attenuates a *broadband* (i.e., white
        # noise) signal. This calculation is obviously not accurate for other
        # types of signals.
        w, h = signal.freqz(self.taps, fs=fs)
        h_mean = np.mean(np.abs(h) ** 2) ** 0.5
        self.filter_sf = 1 / h_mean

        # The RMS value of noise drawn from a uniform distribution is
        # amplitude/sqrt(3). By setting the low and high to sqrt(3) and
        # multiplying by the scaling factors, we can ensure that the noise is
        # initially generated with the desired RMS.
        self.scale = np.sqrt(3) * self.filter_sf * self.sf
        self.reset()

    def reset(self):
        self.zi = self.initial_zi
        self.state = np.random.RandomState(self.seed)
        self.next(len(self.initial_zi + 1))

    def next(self, samples):
        waveform = self.state.uniform(low=-self.scale, high=self.scale, size=samples)
        waveform, self.zi = signal.lfilter(self.taps, [1], waveform, zi=self.zi)
        return waveform * self.polarity

    def max_amplitude(self):
        # Upper bound: the noise is uniform in +/- `scale` before filtering.
        return np.abs(self.taps).sum() * self.scale * abs(self.polarity)


def shaped_noise(fs, level, gains, duration, ntaps=10001, window='hann',
                 polarity=1, seed=1, calibration=None):
    '''
    Generate shaped noise using `scipy.signal.firwin2`.

    Parameters
    ----------
    fs : float
        Sampling rate
    level : float
        Level in units of calibration. If no calibration is provided, noise
        will be scaled such that `rms(noise) == level`.
    gains : dict
        Dictionary mapping frequency breakpoints (Hz) to gain (dB).
    ntaps : int
        Number of taps to use for filter calculation. See
        `scipy.signal.firwin2` for hints on choosing a reasonable value.
    window : {string, (string, float), float, None}
        Window function to use. See `window` parameter of
        `scipy.signal.firwin2` for additional details on acceptable values.
    polarity : {-1, 1}
        Polarity of noise. Useful if you need to present two trials in inverted
        polarity to cancel out electrical artifacts.
    seed : int
        Seed to use for random number generator.
    calibration : {BaseCalibration, None}
        Instance of a `psiaudio.calibration.BaseCalibration` or subclass
        thereof. Used to determine scaling factor for noise amplitude.
    '''
    args = locals()
    args.pop('duration')
    factory = ShapedNoiseFactory(**args)
    samples = int(round(duration * fs))
    return factory.next(samples)


################################################################################
# Tone
################################################################################
def tone(fs, frequency, level, phase=0, polarity=1, calibration=None,
         samples='auto', offset=0, duration=None):

    rms = level if calibration is None else calibration.get_sf(frequency, level)
    if samples == 'auto':
        if duration is None:
            raise ValueError('Must provide either duration or samples')
        samples = int(round(duration * fs))
    elif duration is not None:
        raise ValueError('Cannot specify duration if samples is provided')

    # Since the scaling factor is based on Vrms, we need to convert this to the
    # peak-to-peak scaling factor.
    t = (np.arange(samples, dtype=np.double) + offset)/fs
    return polarity * rms * np.sqrt(2) * np.cos(2 * np.pi * t * frequency + phase)


class ToneFactory(Carrier):

    def __init__(self, fs, frequency, level, phase=0, polarity=1,
                 calibration=None):
        vars(self).update(locals())
        self.reset()

    def reset(self):
        self.offset = 0

    def next(self, samples):
        # Note. At least for 5 msec tones it's faster to just compute the array
        # rather than cache the result.
        waveform = tone(self.fs, self.frequency, self.level, self.phase,
                        self.polarity, calibration=self.calibration,
                        offset=self.offset, samples=samples)
        self.offset += samples
        return waveform

    def max_amplitude(self):
        rms = self.level if self.calibration is None \
            else self.calibration.get_sf(self.frequency, self.level)
        return rms * np.sqrt(2) * 1.1


################################################################################
# SAMTone
################################################################################
def sam_tone(fs, fc, fm, level, depth=1, phase=0, phase_lb=0, phase_ub=0,
             polarity=1, calibration=None, samples='auto', offset=0,
             duration=None, eq_power=True, equalize=True):
    '''
    Generates a SAM tone

    Unlike the alternate approach of combining a SAM envelope with a tone
    carrier, this is specially designed to handle speakers with nonlinear
    outputs as a function of frequency by adjusting the levels of the harmonics
    accordingly.

    Parameters
    ----------
    phase : float
        Starting phase of carrier frequency.
    phase_lb : float
        Starting phase of lower sideband frequency (fc-fm). This is primarily
        for testing and debugging purposes (modifying the starting phase of
        phase_lb and phase_ub will affect the modulation depth).
    phase_ub : float
        Starting phase of upper sideband frequency (fc+fm).
    eq_power : bool
        If True, compensate for modualtion depth so the overall RMS is the same
        when varying modulation depth.  This is useful when doing AM detection
        studies as it minimizes loudness cues.
    equalize : bool
        If True and the calibration is provided, ensure that the sidebands
        (fc-fm, fc+fm) are adjusted to reflect the actual output of the speaker
        at those frequencies. If not provided, the calibration at the carrier
        frequency is used for both the carrier and modulation sidebands.

    # TODO
    '''
    frequencies = fc + fm * np.arange(-1, 2)

    if calibration is not None:
        if equalize:
            sf = calibration.get_sf(frequencies, level)
        else:
            sf = calibration.get_sf(fc, level)
    else:
        sf = level

    # Use https://ccrma.stanford.edu/~jos/st/Sinusoidal_Amplitude_Modulation_AM.html to figure it out
    if depth != 1:
        raise ValueError('sam_tone currently not configured for depths != 1')

    sf = sf * np.array([0.25, 0.5, 0.25])
    if eq_power:
        sf *= sam_eq_power(depth)

    phase = np.array([phase_lb, phase, phase_ub])

    if samples == 'auto':
        if duration is None:
            raise ValueError('Must provide either duration or samples')
        samples = int(round(duration * fs))
    elif duration is not None:
        raise ValueError('Cannot specify duration if samples is provided')

    # Since the scaling factor is based on Vrms, we need to convert this to the
    # peak-to-peak scaling factor.
    t = (np.arange(samples, dtype=np.double) + offset)/fs
    s = polarity * sf[..., np.newaxis] * np.sqrt(2) * \
        np.cos(2 * np.pi * t * frequencies[..., np.newaxis] + phase[..., np.newaxis])
    return np.sum(s, axis=0)


class SAMToneFactory(Carrier):

    def __init__(self, fs, fc, fm, level, depth=1, phase=0, phase_lb=0,
                 phase_ub=0, polarity=1, eq_power=True, equalize=True,
                 calibration=None):
        vars(self).update(locals())
        self.reset()

    def reset(self):
        self.offset = 0

    def next(self, samples):
        # Note. At least for 5 msec tones it's faster to just compute the array
        # rather than cache the result.
        waveform = sam_tone(
            fs=self.fs, fc=self.fc, fm=self.fm, level=self.level,
            depth=self.depth, phase=self.phase, phase_lb=self.phase_lb,
            phase_ub=self.phase_ub, polarity=self.polarity,
            eq_power=self.eq_power, equalize=self.equalize,
            calibration=self.calibration, offset=self.offset, samples=samples
        )
        self.offset += samples
        return waveform

    def max_amplitude(self):
        rms = self.level if self.calibration is None \
            else self.calibration.get_sf(self.fc, self.level)
        return rms * np.sqrt(2) * 1.1 * 3


################################################################################
# SFMTone
################################################################################
def sfm_tone(fs, fc, fm, level, fd, delay=0, polarity=1, calibration=None,
             samples='auto', offset=0, duration=None, equalize=True):
    '''
    Generates a SFM (sinusoidally frequency modulated) tone

    Parameters
    ----------
    fs : float
        Sampling frequency (Hz).
    fc : float
        Center frequency (Hz).
    fm : float
        Modulation frequency (Hz).
    level : float
        The units of level depend on the calibration provided (e.g., typically
        dB SPL). If no calibration is provided, this defines the RMS power of
        the tone.
    fd : float
        Maximum deviation from center frequency.
    delay : float
        Delay, in seconds, before modulation begins.
    equalize : bool
        If True and the calibration is provided, ensure that the sidebands
        (fc-fm, fc+fm) are adjusted to reflect the actual output of the speaker
        at those frequencies. If not provided, the calibration at the carrier
        frequency is used for both the carrier and modulation sidebands.

    # TODO
    '''

    if samples == 'auto' and duration is None:
        raise ValueError('Must provide samples or duration')
        s_total = int(fs * duration)
    else:
        s_total = samples


    s_delay = int(fs * delay)
    s_mod = s_total - s_delay

    ifreq_ss = np.zeros(s_delay) + fc
    t = np.arange(s_mod) / fs
    ifreq_mod = fd * np.sin(fm * 2 * np.pi * t) + fc
    ifreq = np.concatenate((ifreq_ss, ifreq_mod), axis=-1)

    if calibration is not None:
        sf = calibration.get_sf(ifreq, level)
    else:
        sf = level

    phase = np.cumsum(ifreq) / fs
    return np.sqrt(2) * sf * np.sin(2 * np.pi * phase)



################################################################################
# Silence
################################################################################
class SilenceFactory(Carrier):
    '''
    Generate silence

    All channels require at least one continuous output. If no token is
    specified for the continuous output, silence is used.

    Notes
    -----
    The fill_value can be set to a number other than zero for testing (e.g., to
    characterize the effect of a transformation).
    '''

    def __init__(self, fill_value=0):
        self.fill_value = fill_value

    def next(self, samples):
        return np.full(samples, self.fill_value)

    def reset(self):
        pass

    def max_amplitude(self):
        return abs(self.fill_value)

def silence(fs, duration):
    '''
    Utility function for generating silence

    While this is a very simple function, it's provided to ensure consistency
    in calculating the number of samples given sampling rate and duration when
    using this in the context of other functions that actually generate a
    waveform.
    '''
    samples = int(round(fs * duration))
    return np.zeros(samples)


################################################################################
# Square waveform
################################################################################
class SquareWaveFactory(Carrier):

    def __init__(self, fs, level, frequency, duty_cycle):
        self.sf = level
        self.cycle_samples = int(round(fs/frequency))
        self.on_samples = int(round(self.cycle_samples * duty_cycle))
        self.reset()

    def reset(self):
        self.offset = 0

    def next(self, samples):
        # Position of each sample within its cycle. (This used to restart the
        # cycle at the beginning of every block, since the offset was never
        # advanced.)
        position = (self.offset + np.arange(samples)) % self.cycle_samples
        waveform = np.where(position < self.on_samples, self.sf, 0.0)
        self.offset += samples
        return waveform

    def max_amplitude(self):
        return abs(self.sf) if self.on_samples > 0 else 0.0


################################################################################
# Repeat
################################################################################
class RepeatFactory(FixedWaveform):

    def __init__(self, fs, n, skip_n, rate, delay, input_factory):
        vars(self).update(locals())
        self.reset()

    def get_duration(self):
        return (self.n + self.skip_n) / self.rate

    def reset(self):
        self.offset = 0
        self.input_factory.reset()
        waveform = self.input_factory.get_samples_remaining()
        self.waveform = repeat(waveform, self.fs, self.n, self.skip_n,
                               self.rate, self.delay)

    def max_amplitude(self):
        return self.input_factory.max_amplitude()


def repeat(waveform, fs, n, skip_n, rate, delay):
    s_period = int(round(fs / rate))
    s_waveform = len(waveform)
    s_delay = int(round(fs * delay))

    if s_waveform > (s_period - s_delay):
        t_waveform = s_waveform / fs
        t_period = s_period / fs
        t_delay = s_delay / fs
        raise ValueError('Waveform too long to repeat. '
                         f'Waveform is {t_waveform} s long starting at a delay '
                         f'of {t_delay}. Total repeat period is {t_period}.')

    result = np.zeros((n + skip_n, s_period))
    result[skip_n:, s_delay:s_delay+s_waveform] = waveform
    return result.ravel()


################################################################################
# Chirp
################################################################################
def chirp(fs, start_frequency, end_frequency, duration, level,
          calibration=None, window='boxcar', equalize=False,
          max_correction=np.inf, audiogram_weighting=None):
    '''
    Notes
    -----
    Windowing algorithm was implemented as described in Neumann et al., 1994 to
    enable implementation of the Hann windowed chirp in the middel ear acoustic
    reflex assay described by Valero et al., 2016.
    '''

    # Compute the window and get the normalized integral. This is used to
    # adjust the instantaneous frequency so that we "dwell" longer on
    # frequencies that are attenuated at the boundaries of the window.
    n = int(fs * duration)
    w = signal.get_window(window, n)
    wi_norm = np.cumsum(w ** 2) / np.sum(w ** 2)
    ifreq = wi_norm * (end_frequency - start_frequency) + start_frequency

    # Now, we calculate the phase (the time integral of frequency). Divide by
    # fs is equivalent to multiplying by the period (i.e., dt).
    phase = np.cumsum(ifreq) / fs

    # Figure out scaling factor. If no calibration is provided, assume that
    # level is specified in Vrms.
    if calibration is None:
        if equalize:
            raise ValueError('Cannot equalize signal without calibration')
        sf = level
    else:
        if not equalize:
            sf = calibration.get_mean_sf(start_frequency, end_frequency, level)
        else:
            sf = calibration.get_sf(ifreq, level)

    if max_correction is not None and equalize:
        sf = apply_max_correction(sf, max_correction)

    if audiogram_weighting is not None:
        sf = apply_audiogram_weighting(ifreq, sf, audiogram_weighting)

    # We need to normalize the window so that it has a RMS of 1. Then, we
    # multiply by the square root of 2 since we are using the sin function
    # (e.g. Vpeak = np.sqrt(2) * Vrms). Finally, multiply by the scaling factor
    # that gives us our desired level.
    w /= util.rms(w)
    return np.sqrt(2) * sf * w * np.sin(2 * np.pi * phase)


class ChirpFactory(FixedWaveform):

    def __init__(self, fs, start_frequency, end_frequency, duration, level,
                 calibration, window='boxcar', equalize=False,
                 max_correction=np.inf, audiogram_weighting=None):
        kwargs = locals()
        kwargs.pop('self')
        vars(self).update(kwargs)
        self.waveform = chirp(**kwargs)
        self.reset()


################################################################################
# Click
################################################################################
class ClickFactory(FixedWaveform):

    def __init__(self, fs, duration, level, polarity, calibration):
        vars(self).update(locals())
        n = int(fs*duration)
        sf = calibration.get_sf(0, level)
        self.waveform = polarity * sf * np.ones(n)
        self.reset()


################################################################################
# Bandlimited Click
################################################################################
def _click_waveform(psd, freq, n_window):
    csd = psd * np.exp(-1j * freq * 2 * np.pi * 0.5)
    waveform = util.csd_to_signal(csd)
    # The click is centered
    n = waveform.shape[-1]
    lb = int(round(n / 2 - n_window / 2))
    waveform = waveform[lb:lb+n_window]
    padding = round((n_window - n) / 2)
    if padding > 0:
        waveform = np.pad(waveform, padding, 'constant', constant_values=0)
    return waveform


def bandlimited_click(fs, flb, fub, window=0.1, level=1, level_unit='rms',
                      calibration=None, equalize=False, max_correction=np.inf,
                      audiogram_weighting=None):
    '''
    Generate bandlimited click.

    Parameters
    ----------
    fs : float
        Sampling rate of waveform
    flb : float
        Lower frequency of click passband
    fub : float
        Upper frequency of click passband
    window : float
        Duration of window to embed click in.  The click waveform will be
        symmetric around the center of the window.
    level : float
        Overall level of click. See notes regarding level calculation.
    level_unit : {'peak', 'average'}
        If 'peak', click level is peak power using a peak to
        average power ratio. The min/max of the returned waveform will always
        be identical regardless of the window.
    '''
    n_window = int(round(window * fs))
    n = int(round(fs))

    freq = np.fft.rfftfreq(n, d=1/fs)
    psd = np.zeros_like(freq)
    m = (freq >= flb) & (freq < fub)

    if equalize and calibration is None:
        raise ValueError('Calibration required to equalize click')

    if calibration is None:
        sf = level
    else:
        band_level = util.band_to_spectrum_level(level, m.sum())
        sf = calibration.get_sf(freq[m], band_level)

    if max_correction is not None and equalize:
        sf = apply_max_correction(sf, max_correction)

    if not equalize:
        sf = np.mean(sf)

    if audiogram_weighting is not None:
        sf = apply_audiogram_weighting(freq[m], sf, audiogram_weighting)

    psd[m] = sf
    waveform = _click_waveform(psd, freq, n_window)

    if level_unit == 'peak':
        # Convert mask to 0 and 1.
        waveform_norm = _click_waveform(m.astype('float'), freq, n)
        papr = waveform_norm.ptp() / util.rms(waveform_norm)
        waveform /= papr
        log.info('Calculated crest factor for bandlimited click is %.1f.', util.db(papr))
    elif level_unit == 'rms':
        pass
    else:
        raise ValueError('Unsupported level unit')

    return waveform


class BandlimitedClickFactory(FixedWaveform):

    def __init__(self, fs, flb, fub, window, level, calibration=None,
                 equalize=False, max_correction=np.inf,
                 audiogram_weighting=None):
        kwargs = locals()
        kwargs.pop('self')
        vars(self).update(kwargs)
        self.waveform = bandlimited_click(**kwargs)
        self.reset()


################################################################################
# Wavfiles
################################################################################
def wav_to_float(waveform, legacy_scaling=True):
    '''
    Convert samples read from a wav file to floating point, where full scale
    is -1.0 to 1.0.

    Parameters
    ----------
    waveform : ndarray
        Samples as returned by `scipy.io.wavfile.read`. Floating-point samples
        are already in the range -1.0 to 1.0. Signed integer samples (16- and
        32-bit, as well as 24-bit, which scipy returns as 32-bit) are divided
        by the magnitude of the most negative value, so 0 stays 0. Unsigned
        8-bit samples are centered on 128, as the wav format defines them.
    legacy_scaling : bool
        If True, convert integer samples the way psiaudio used to, which
        stretched the full integer range onto -1.0 to 1.0. That adds a small
        offset (0 in a 16-bit file becomes 1.5e-5) and does not center 8-bit
        files on 128. Use it to reproduce stimuli played (and data collected)
        before this was corrected.

    Returns
    -------
    ndarray
        Writable floating-point copy of the samples (never the read-only
        memory map that `wavfile.read(..., mmap=True)` returns).
    '''
    if np.issubdtype(waveform.dtype, np.floating):
        return np.array(waveform)
    if legacy_scaling:
        ii = np.iinfo(waveform.dtype)
        waveform = waveform.astype(np.float32)
        return (waveform - ii.min) / (ii.max - ii.min) * 2 - 1
    if waveform.dtype == np.uint8:
        return (waveform.astype(np.float32) - 128) / 128
    if np.issubdtype(waveform.dtype, np.signedinteger):
        return waveform.astype(np.float32) / -np.iinfo(waveform.dtype).min
    raise ValueError(f'Unsupported wav sample type: {waveform.dtype}')


@fast_cache
def load_wav(fs, filename, level=None, calibration=None, normalization=None,
             legacy_scaling=True, calibration_frequency=None):
    '''
    Load wav file, scale, and resample

    Parameters
    ----------
    fs : float
        Desired sampling rate for wav file. If wav file sampling rate is
        different, it will be resampled to the correct sampling rate using a
        FFT-based resampling algorithm.
    filename : {str, Path}
        Path to wav file
    level : {None, float}
        Level to present wav files at. If normalization is `'pe'`, level will
        be in units of peSPL (assuming calibration is in units of SPL): the
        waveform's peak is set to the RMS of a sine at `level`, the same
        convention as psiaudio's clicks. If normalization is in `'rms'`,
        level will be dB SPL RMS.
    calibration : {None, Calibration}
        Used to scale waveform to appropriate peSPL. If not provided,
        waveform is not scaled.
    normalization : {None, 'pe', 'rms'}
        Method for rescaling waveform. If None, no rescaling is done. If
        `'pe'`, rescales to peak-equivalent so the max value of the waveform
        matches the target level. If `'rms'`, rescales so that the RMS value of
        the waveform matches the target level.
    legacy_scaling : bool
        If True (the default), scale the waveform exactly as psiaudio used to,
        so that stimuli match those played when data was collected with
        earlier versions. Legacy scaling converts integer samples with a small
        offset (see `wav_to_float`), and `'pe'` normalization divides by the
        largest *positive* value, so a waveform whose negative peak is larger
        ends up above the target level. Set to False for the corrected
        scaling.
    calibration_frequency : {None, float}
        Frequency (Hz) at which the calibration sets the level. If None, with
        RMS normalization and without legacy scaling, the calibration is
        weighted by the file's spectrum instead (see
        `psiaudio.calibration.BaseCalibration.get_spectrum_sf`), so the file
        plays at `level` whatever the shape of the calibration. Otherwise
        (peak-equivalent levels are defined by a tone, and legacy scaling
        reproduces what earlier versions played) it is 1 kHz. Weighting by
        the spectrum needs the sensitivity across the calibrated range, so a
        `PointCalibration` requires one of its frequencies here.
    '''
    log.info('Loading %s', filename)
    file_fs, waveform = wavfile.read(filename, mmap=True)
    waveform = wav_to_float(waveform, legacy_scaling)

    if normalization is None:
        pass
    elif normalization == 'pe':
        if legacy_scaling:
            waveform = waveform / waveform.max()
        else:
            # Peak-equivalent, as psiaudio defines it elsewhere: the peak is
            # set to the RMS of a sine at `level` (scaling by the calibration
            # below gives that RMS). Largest absolute value, so a waveform
            # whose negative peak is larger than its positive one is not
            # scaled above the target level.
            waveform = waveform / np.abs(waveform).max()
    elif normalization == 'rms':
        waveform = waveform / util.rms(waveform)
    else:
        raise ValueError(f'Unrecognized normalization: {normalization}')

    if calibration is not None:
        if calibration_frequency is None and normalization == 'rms' \
                and not legacy_scaling:
            frequency, power = util.band_power(waveform, file_fs)
            sf = calibration.get_spectrum_sf(frequency, power, level)
        else:
            if calibration_frequency is None:
                calibration_frequency = 1e3
            sf = calibration.get_sf(calibration_frequency, level)
        waveform *= sf

    # Resample if sampling rate does not match
    if fs != file_fs:
        waveform_resampled = util.resample_fft(waveform, file_fs, fs)
        return waveform_resampled

    return waveform


class WavFileFactory(FixedWaveform):

    def __init__(self, fs, filename, level=None, calibration=None,
                 normalization='pe', legacy_scaling=True,
                 calibration_frequency=None):
        '''
        See `load_wav` for the parameters.
        '''
        self.fs = fs
        self.filename = filename
        self.level = level
        self.calibration = calibration
        self.normalization = normalization
        self.legacy_scaling = legacy_scaling
        self.calibration_frequency = calibration_frequency
        self.reset()

    @property
    def waveform(self):
        return load_wav(self.fs, self.filename, self.level, self.calibration,
                        normalization=self.normalization,
                        legacy_scaling=self.legacy_scaling,
                        calibration_frequency=self.calibration_frequency)


class WavSequenceFactory(ContinuousWaveform):

    def __init__(self, fs, path, level=None, calibration=None, duration=-1,
                 normalization='pe', legacy_scaling=True,
                 calibration_frequency=None):
        '''
        Parameters
        ----------
        fs : float
            Sampling rate of output. If wav file sampling rate is different, it
            will be resampled to the correct sampling rate using a FFT-based
            resampling algorithm.
        path : {str, Path}
            Path to directory containing wav files.
        level : float
            Level to present wav files at (currently peSPL due to how the
            normalization works).
        calibration : instance of Calibration
            Used to scale waveform to appropriate peSPL. If not provided,
            waveform is not scaled.
        duration : {None, float}
            Duration of each wav file. If None, the wav file is loaded at the
            beginning so that durations can be established. For large
            directories, this can slow down the startup time of the program.
            Knowing the exact duration may be important for some downstream
            operations. For example, epoch extraction relative to the
            presentation time of a particular wav file; estimating the overall
            duration of the entire wav sequence, etc.  If you don't have a need
            for these operations and want to speed up loading of wav files, set
            this value to -1 (the default).
        normalization : {'pe', 'rms'}
            Method for rescaling waveform. If `'pe'`, rescales to
            peak-equivalent so the max value of the waveform matches the target
            level. If `'rms'`, rescales so that the RMS value of the waveform
            matches the target level.
        legacy_scaling : bool
            See `load_wav`.
        calibration_frequency : {None, float}
            See `load_wav`.
        '''
        self.wav_files = wavs_from_path(
            fs, path, level=level, calibration=calibration,
            normalization=normalization, legacy_scaling=legacy_scaling,
            calibration_frequency=calibration_frequency)
        self.fs = fs
        self.duration = duration
        self.reset()

    def reset(self):
        self.queue = queue.BlockedRandomSignalQueue(self.fs)
        metadata = [{'filename': fh.filename.name} for fh in self.wav_files]
        self.queue.extend(self.wav_files, np.inf, duration=self.duration, metadata=metadata)

    def next(self, samples):
        return self.queue.pop_buffer(samples)

    def connect(self, *args, **kwargs):
        return self.queue.connect(*args, **kwargs)

    def max_amplitude(self):
        # The files play one at a time, so the loudest one sets the peak.
        return max((f.max_amplitude() for f in self.wav_files), default=0.0)


def wavs_from_path(fs, path, *args, **kwargs):
    return [WavFileFactory(fs, filename, *args, **kwargs) \
            for filename in Path(path).glob('*.wav')]


class PreparedWavFileFactory(Waveform):
    '''
    Plays a wav file from its prepared (pre-resampled) copy.

    For long files (e.g., an hour of speech) that would be slow to resample,
    and too large to hold as float64, when the experiment starts. The file
    must first be prepared for `fs` (see `psiaudio.wav_cache`, usually through
    the ``psiaudio-prepare-wavs`` command); if it has not been, or has changed
    since, `psiaudio.wav_cache.WavCacheError` is raised.

    The samples stay as prepared (float32, unscaled) and are scaled as they
    are played, so copies of the factory (e.g., one per trial in a queue, or
    one per polarity) share them instead of each holding its own.

    Parameters
    ----------
    fs : float
        Sampling rate of the output.
    filename : {str, Path}
        Wav file.
    level : {None, float}
        Level to present the file at. With RMS normalization, dB SPL RMS; with
        `'pe'`, dB peSPL (see `load_wav`). Ignored without a calibration.
    calibration : {None, Calibration}
        Used to scale the waveform to `level`. With RMS normalization, the
        calibration is weighted by the file's spectrum (saved when it was
        prepared, see `psiaudio.wav_cache`), so the file plays at `level`
        whatever the shape of the calibration (see
        `psiaudio.calibration.BaseCalibration.get_spectrum_sf`). Otherwise
        the calibration at 1 kHz is used (see `calibration_frequency`).
    normalization : {None, 'pe', 'rms', 'rms_active'}
        What is set to `level`: the peak (`'pe'`), the RMS over the whole file
        (`'rms'`) or over its active (non-silent) frames only
        (`'rms_active'`, see `psiaudio.wav_cache.active_stats`). If None, the
        file is played as is (full scale is 1).
    reference_rms : {None, float}
        RMS to normalize by in place of the file's own (e.g., the RMS of the
        whole corpus, see `psiaudio.wav_cache.pooled_rms`, so that files keep
        their level relative to one another). Only for RMS normalization.
        With the file's own spectrum (the default), each file plays at its
        level relative to the corpus in dB SPL: `level` + 20 log10(file RMS /
        `reference_rms`). See `spectrum` for the alternative.
    calibration_frequency : {None, float}
        Frequency (Hz) at which the calibration sets the level, in place of
        weighting it by the spectrum (e.g., 1e3 for the level as versions
        before the spectrum was used set it). If None, the spectrum is used
        with RMS normalization and 1 kHz otherwise (peak-equivalent levels
        are defined by a tone). A `PointCalibration` has no sensitivity
        between its frequencies to weight by, so with RMS normalization it
        requires one of its frequencies here.
    spectrum : {None, tuple of arrays}
        Power spectrum (frequency, power) to weight the calibration by in
        place of the file's own (e.g., that of the whole corpus, see
        `psiaudio.wav_cache.pooled_spectrum`). Only for RMS normalization.
        With `reference_rms`, a shared spectrum gives every file of the
        corpus the same gain, so their relative levels in volts are kept and
        the corpus as a whole plays at `level` exactly, but each file's level
        in dB SPL then depends on how its spectrum differs from the corpus's
        where the calibration is not flat. With each file's own spectrum,
        each file's dB SPL relative to the corpus is right instead, and the
        corpus as a whole plays at about `level`.
    polarity : {1, -1}
        Polarity of the waveform.
    preload : bool
        If True, read the samples into memory up front. Otherwise they are
        memory-mapped and read as they are played.
    '''

    def __init__(self, fs, filename, level=None, calibration=None,
                 normalization='rms', reference_rms=None, polarity=1,
                 preload=False, calibration_frequency=None, spectrum=None):
        from . import wav_cache
        if polarity not in (1, -1):
            raise ValueError(f'Polarity must be 1 or -1. Got {polarity}.')
        if normalization not in (None, 'pe', 'rms', 'rms_active'):
            raise ValueError(f'Unrecognized normalization: {normalization}')
        if reference_rms is not None and normalization not in \
                ('rms', 'rms_active'):
            raise ValueError('reference_rms requires RMS normalization')
        if spectrum is not None and normalization not in \
                ('rms', 'rms_active'):
            raise ValueError('spectrum requires RMS normalization')
        if spectrum is not None and calibration_frequency is not None:
            raise ValueError('Give spectrum or calibration_frequency, not '
                             'both')

        self.fs = fs
        self.filename = Path(filename)
        self.level = level
        self.calibration = calibration
        self.normalization = normalization
        self.reference_rms = reference_rms
        self.calibration_frequency = calibration_frequency
        self.spectrum = spectrum
        self.polarity = polarity
        self.preload = preload
        self.samples, self.info = wav_cache.load_prepared(filename, fs,
                                                          preload)

        if normalization is None:
            reference = 1
        elif normalization == 'pe':
            reference = self.info['peak']
        elif reference_rms is not None:
            reference = reference_rms
        else:
            reference = wav_cache.file_rms(self.info,
                                           normalization == 'rms_active')
        if reference == 0:
            raise ValueError(f'Cannot normalize {filename}: it is silent')
        #: What the samples are divided by (peak or RMS) before scaling.
        self.reference = reference

        if calibration is None:
            sf = 1
        elif calibration_frequency is None and \
                normalization in ('rms', 'rms_active'):
            if spectrum is None:
                spectrum = wav_cache.file_spectrum(self.info)
            sf = calibration.get_spectrum_sf(*spectrum, level)
        else:
            if calibration_frequency is None:
                calibration_frequency = 1e3
            sf = calibration.get_sf(calibration_frequency, level)
        #: Factor the prepared samples are multiplied by as they are played.
        self.scale_factor = polarity * sf / reference
        self.reset()

    def __deepcopy__(self, memo):
        # The samples never change, so copies share them (a memory-mapped or
        # preloaded hour of audio is over a gigabyte).
        new = copy.copy(self)
        new.reset()
        return new

    def with_polarity(self, polarity):
        '''
        Copy of the factory in `polarity` (1 or -1), sharing the samples.
        '''
        if polarity not in (1, -1):
            raise ValueError(f'Polarity must be 1 or -1. Got {polarity}.')
        new = copy.deepcopy(self)
        new.scale_factor = self.scale_factor * polarity / self.polarity
        new.polarity = polarity
        return new

    def reset(self):
        self.offset = 0

    def next(self, samples):
        samples = int(samples)
        result = np.zeros(samples)
        segment = self.samples[self.offset:self.offset + samples]
        result[:len(segment)] = segment
        result *= self.scale_factor
        self.offset += samples
        return result

    def n_samples(self):
        return self.info['n_samples']

    def n_samples_remaining(self):
        return max(0, self.n_samples() - self.offset)

    def get_duration(self):
        return self.n_samples() / self.fs

    def is_complete(self):
        return self.offset >= self.n_samples()

    def max_amplitude(self):
        # From the sidecar, so the samples need not be read.
        return self.info['peak'] * abs(self.scale_factor)


################################################################################
# STM - spectrotemporal modulation
################################################################################
def _preprocess_stm(frequency, phase='random', amplitude=None, level=1,
                    calibration=None):
    if isinstance(frequency, dict):
        if 'fc' in frequency:
            fc = frequency['fc']
            o = frequency['octaves']
            flb, fub = np.round(2 ** (np.log2(fc) + [-o/2, o/2])).astype('i')
            f = np.arange(flb, fub)
            if 'rolloff_octaves' in frequency:
                rolloff_octaves = frequency['rolloff_octaves']
                rolloff = frequency['rolloff']
                flb, fub = f.min(), f.max()
                flb_full = int(2**(np.log2(flb) - rolloff_octaves))
                fub_full = int(2**(np.log2(fub) + rolloff_octaves))
                f = np.arange(flb_full, fub_full)
                window = np.ones_like(f, dtype=np.double)
                window[f > fub] = (fub / f[f > fub]) ** rolloff
                window[f < flb] = (f[f < flb] / flb) ** rolloff
            else:
                window = np.ones_like(f)
        else:
            raise ValueError('Unsupported configuration for frequency')
    else:
        f = np.asarray(frequency)
        window = np.ones_like(f)

    if calibration is not None:
        spectrum_level = util.band_to_spectrum_level(level, len(f))
        base_sf = calibration.get_sf(f, spectrum_level).mean()
    else:
        base_sf = level
    sf = base_sf * window

    if amplitude == 'white':
        a = sf * rayleigh.rvs(0, 1/np.sqrt(np.pi/2), size=f.shape)
    elif amplitude == 'pink':
        a = sf * rayleigh.rvs(0, 1/np.sqrt(np.pi/2), size=f.shape) / np.sqrt(f)
    elif amplitude is None:
        a = sf
    else:
        raise ValueError(f'Unrecognized option for amplitude: "{amplitude}"')

    if phase == 'random':
        p = np.random.uniform(0, 2*np.pi, f.shape)
    elif np.isscalar(phase):
        p = np.full_like(f, phase)
    else:
        p = np.asarray(phase)
    return f, a, p, base_sf


def stm_classic(fs, frequency, level=1, phase='random', amplitude='white',
                depth=1, cps=4, cpo=2, duration=1, mod_type='linear',
                calibration=None):
    '''
    Generates linear or exponential spectro-temporal modulations using the
    classic approach of generating a waveform for each frequency and then
    summing.

    This approach is slow, and is meant only for reference to compare with the
    faster `stm` approach.
    '''
    samples = int(duration * fs)
    frequency, amplitude, phase, _ = _preprocess_stm(
        frequency, phase, amplitude, level, calibration
    )
    amplitude *= np.sqrt(2)

    t = np.arange(samples)[:, np.newaxis] / fs
    carrier = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    phi = 2 * np.pi * cpo * np.log2(frequency / frequency.min())
    if mod_type in ('linear', 'lin'):
        env = 1 + depth * np.sin(2 * np.pi * cps * t + phi)
    elif mod_type in ('exponential', 'exp'):
        env = 10 ** (depth / 20 * np.sin(2 * np.pi * cps * t + phi))
    w = carrier * env
    return w.sum(axis=1)


def stm(fs, frequency, level=1, phase='random', amplitude='white', depth=1,
        cps=4, cpo=2, duration=1, mod_type='linear', n_sidebands=10,
        calibration=None, return_type='time', masker=None):
    '''
    Generates linear or exponential spectro-temporal modulations using an
    inverse FFT approach.

    Parameters
    ----------
    fs : float
        Sampling rate
    frequency : {scalar, 1D array, dict}
        Carrier frequencies in modulation. If a scalar, this will be an
        amplitude-modulated tone. If an array, then the nature of the stimulus
        will depend on the phase. If random, then this will be
        spectrotemporally modulated noise. If a dictionary, then it should have
        `fc` (center frequency) and `octaves` as keys, indicating the center
        frequency and bandwidth of the noise. The upper and lower edges of the
        noise band will be configured so that they are equidistant from `fc` on
        an octave scale.
    amplitude : {None, 'white', 'pink'}
        Amplitude of carrier frequencies
        TODO
    phase : {float, 1D array, 'random'}
        Phase of carrier frequencies
        TODO
    depth : float
        If mod_type is exponential, depth is in dB, otherwise fractional on the
        scale 0 to 1.
    cps : float (Hz)
        Cycles per second of modulation.
    cpo : float (Hz)
        Cycles per octave of modulation.
    duration : float (sec)
        Duration of stimulus.
    mod_type : {'linear', 'lin', 'exponential', 'exp'}
        How depth of the modulation is generated.
    n_sidebands : int
        Number of sidebands for approximating the classic approach to
        spectrotemporal modulation.
    return_type : {'time', 'csd'}
        If 'time', returns the time-domain waveform. If 'csd'
    masker : {None, dict}
        Add unmodulated masker to the stimulus. Keys must include `fc` (center
        frequency), `octaves`, `relative_level`, and `type`. If None, no masker
        is added. The masker type can either be `"flanking"` (i.e., masker
        noise is only added to either side of the STM), or `"full"` (i.e.,
        masker noise is added across the full frequency range specified by `fc`
        and `octaves`). `relative_level` is specified relative to the spectrum
        level of the STM.

    Note
    ----
    For exponential modulation, implements the algorithm described in J.
    Acoust. Soc. Am. 149, 1434-1443 (2021) https://doi.org/10.1121/10.0003604
    (Stavropoulos et al.).
    '''
    if np.abs(depth) > 60:
        raise ValueError('Not well behaved for large modulation depths')

    N = int(duration * fs)
    df = fs / N

    if int(df) != df:
        raise ValueError('Duration must be an integer multiple of sampling rate')

    f, a, p, base_sf = _preprocess_stm(
        frequency, phase, amplitude, level, calibration
    )

    # Keep only real part of spectrum plus DC
    csd = np.zeros(int(N/2 + 1), dtype=np.complex128)

    # This defines the phase shift with increasing frequency (i.e., the
    # spectralPhase parameter in the SuppPub1.m file)
    phi = 2 * np.pi * cpo * np.log2(f / f.min())

    if mod_type in ('linear', 'lin'):
        fi = (f / df).astype('i')
        fu = ((f + cps) / df).astype('i')
        fl = ((f - cps) / df).astype('i')
        csd[fi] += a * np.exp(1j * p)
        csd[fu] += 0.5 * depth * a * np.exp(1j * (p + phi))
        csd[fl] += 0.5 * depth * a * np.exp(1j * (p - phi))

        sf = np.array([a, 0.5 * depth * a, 0.5 * depth * a])
        p_sum = np.sum(sf ** 2)

        # The square root of the sum of squares of the individual components
        # gives us the scaling factor that we need to use to normalize the
        # signal so that it always returns the same RMS power regardless of
        # modulation depth.
        csd /= np.sqrt(p_sum)

    elif mod_type in ('exponential', 'exp'):
        M_prime = (depth / 20) * np.log(10)
        # Even bands (including center frequency since when k=0, everything
        # collapses to the definition for the base in table II)
        k = np.arange(-n_sidebands, n_sidebands+1, 2)[:, np.newaxis]
        ki = ((f + k * cps) / df).astype('i')
        sf = ((-1)**(k/2)) * iv(np.abs(k), M_prime)
        p_sum = np.sum(sf ** 2)

        c = sf * a * np.exp(1j * (p + k * phi + np.pi/2))
        # Use add.at since ki can have duplicate indices when modulation
        # sidebands overlap for some carriers).
        np.add.at(csd, ki, c)

        # Odd bands
        k = np.arange(-(n_sidebands-1), n_sidebands, 2)[:, np.newaxis]
        ki = ((f + k * cps) / df).astype('i')
        sf = ((-1)**((k-1)/2)) * iv(np.abs(k), M_prime)
        p_sum += np.sum(sf ** 2)
        c = sf * a * np.exp(1j * (p - np.pi/2 + k * phi + np.pi/2))
        np.add.at(csd, ki, c)

        # The square root of the sum of squares of the Bessel component gives
        # us the scaling factor that we need to use to normalize the signal so
        # that it always returns the same RMS power regardless of modulation
        # depth.
        csd /= np.sqrt(p_sum)

    if masker is not None:
        valid_keys = ['fc', 'octaves', 'rolloff_octaves', 'rolloff']
        frequency = {k: v for k, v in masker.items() if k in valid_keys}
        gain = util.dbi(masker.get('gain', 0))
        f, a, p, _ = _preprocess_stm(frequency, phase, amplitude, base_sf * gain)
        eps = np.abs(csd).max() * util.dbi(-60)

        masker_type = masker.get('type', 'flanking')
        if masker_type == 'flanking':
            m = np.abs(csd[f]) > eps
            a[m] = 0
            csd[f] += a * np.exp(1j * p)
        elif masker_type == 'full':
            csd[f] += a * np.exp(1j * p)

    if return_type == 'time':
        return util.csd_to_signal(csd)
    else:
        return csd


################################################################################
# SFM - sinusoidal frequency modulation
################################################################################
def sfm(fs, fc, fm, depth, duration, level, calibration=None, equalize=False,
        max_correction=np.inf):
    '''
    Generates linear or exponential spectro-temporal modulations using an
    inverse FFT approach.

    Parameters
    ----------
    fs : float
        Sampling rate.
    fc : float
        Carrier frequency.
    fm : float
        Modulation frequency (in same units as `fc`).
    depth : float
        Depth of modulation (in same units as `fm` and `fc`).
    duration : float
        Duration of waveform in seconds.
    level : float
        RMS level of stimulus. If no calibration is provided, this is assumed
        to be in units of Volts.
    calibration : {None, Calibration}
        Instance of a psiaudio.calibration class that can be used to calculate
        the amplitude of the waveform to obtain the desired level.
    equalize : bool
        If True, the calibration is used to compensate for changes in speaker
        output as a function of frequency.
    max_correction : float
        If equalize is True, limit the amount, in dB, of the equalization.
    '''

    # Calculate instantaneous frequency of the signal.
    n_samples = int(duration * fs)
    t = np.arange(n_samples) / fs
    ifreq = fc + depth * np.sin(2 * np.pi * fm * t)

    # Convert to angular frequency and integrate to get phase.  fs is
    # equivalent to multiplying by the period (i.e., dt).
    phase = np.cumsum(2 * np.pi * ifreq) / fs

    # Figure out scaling factor. If no calibration is provided, assume that
    # level is specified in Vrms.
    if (calibration is None) and equalize:
        raise ValueError('Cannot equalize signal without calibration')
    elif (calibration is None):
        sf = level
    elif equalize:
        sf = calibration.get_sf(ifreq, level)
        if max_correction is not None:
            sf = apply_max_correction(sf, max_correction)
    else:
        sf = calibration.get_mean_sf(fc-depth, fc+depth, level)

    return np.sqrt(2) * sf * np.cos(phase)


################################################################################
# Basic utility functions for the most common use-cases.
################################################################################
def ramped_tone(fs, frequency, level, duration, rise_time=None,
                window='cosine-squared', phase=0, calibration=None):
    carrier = tone(fs=fs, frequency=frequency, level=level, phase=phase,
                   calibration=calibration, duration=duration)
    env = envelope(window=window, fs=fs, rise_time=rise_time,
                   duration=duration)
    return carrier * env


def apply_sam_envelope(waveform, fs, depth, fm, delay, equalize):
    env = sam_envelope(offset=0, samples=len(waveform), fs=fs, depth=depth,
                       fm=fm, delay=delay, equalize=equalize)
    return env * waveform


def apply_cos2envelope(waveform, fs, rise_time, duration=None, start_time=0):
    if duration is None:
        duration = len(waveform)/fs
    env = cos2envelope(fs=fs, duration=duration, rise_time=rise_time, offset=0,
                       start_time=start_time, samples=len(waveform))
    return env * waveform


def gap(fs, fc, octaves, gap, durations, rise_time, level, calibration,
        filter_rolloff=1, use_sos=True, constant_level=True, seed=None):
    """
    Generate an acoustic gap stimulus consisting of two markers separated by silence.

    The stimulus applies an amplitude envelope with Gaussian onset and offset ramps
    to a carrier signal. If `octaves` is greater than 0, the carrier is bandlimited 
    noise centered at `fc`. If `octaves` is 0, the carrier is a pure tone at `fc`.

    Parameters
    ----------
    fs : int or float
        The sampling frequency of the signal in Hz.
    fc : int or float
        The center frequency of the bandlimited noise, or the exact frequency of 
        the pure tone if `octaves` is 0, in Hz.
    octaves : float
        The bandwidth of the noise carrier in octaves. If set to 0, the function 
        generates a pure tone instead of noise.
    gap : float
        The duration of the silent gap separating the two markers, in seconds.
    durations : list/array of float
        The durations of the acoustic markers separating the gap, in seconds.
        Must be at least two (for a single gap).
    rise_time : float
        The rise and fall time for the Gaussian envelope windows, in seconds.
    level : float
        The target sound pressure level (SPL) of the carrier signal in dB.
    calibration : float or object
        The calibration factor or object required by the carrier generation 
        functions to correctly scale the output amplitude based on the `level`.
    constant_level : bool
        If True, rescales the overall waveform to ensure that there are no
        level cues introduced by the gap.
    seed : None or int
        Seed to use for randomness. Set to None to vary the token on each trial.

    Returns
    -------
    ndarray
        A 1D numpy array containing the generated audio waveform of the gap stimulus.
    """
    envelopes = []
    for d in durations:
        e = envelope(
            fs=fs,
            window='gaussian',
            rise_time=rise_time,
            duration=d,
        )
        envelopes.append(e)
        g = np.zeros(int(round(gap * fs)))
        envelopes.append(g)

    # Don't include the final envelope, which is the zero-padded gap that was
    # created in the loop. We only want the silent portions to appear in
    # between the durations.
    env = np.concatenate(envelopes[:-1])

    if octaves != 0:
        fl = fc / (2 ** (octaves / 2))
        fh = fc * (2 ** (octaves / 2))
        carrier = bandlimited_noise(
            fs=fs,
            level=level,
            fl=fl,
            fh=fh,
            samples=len(env),
            calibration=calibration,
            filter_rolloff=filter_rolloff,
            use_sos=use_sos,
            seed=seed,
        )
    else:
        carrier = tone(
            fs=fs,
            level=level,
            frequency=fc,
            samples=len(env),
            calibration=calibration,
        )

    waveform = env * carrier
    if constant_level:
        waveform *= util.rms(carrier) / util.rms(waveform)
    return waveform
