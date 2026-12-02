import logging
log = logging.getLogger(__name__)

from importlib import resources

from scipy.interpolate import interp1d
from scipy import signal
import numpy as np
import pandas as pd

from . import util
from .stim import apply_max_correction, fast_cache


################################################################################
# Exceptions
################################################################################
mesg = '''
Unable to run the calibration. Please double-check that the microphone and
speaker amplifiers are powered on and that the devices are positioned properly.
If you keep receiving this message, the microphone and/or the speaker may have
gone bad and need to be replaced.

{}
'''
mesg = mesg.strip()


thd_err_mesg = 'Total harmonic distortion for {:.1f}Hz is {:.1f}%'
nf_err_mesg = 'Power at {:.1f}Hz has SNR of {:.2f}dB'


class CalibrationError(Exception):
    """
    Base exception for calibration errors.

    Parameters
    ----------
    message : str
        Description of the calibration error.
    """

    def __init__(self, message):
        self.message = message

    def __str__(self):
        return self.message


class CalibrationTHDError(CalibrationError):
    """
    Exception raised when total harmonic distortion (THD) exceeds limits.

    Parameters
    ----------
    frequency : float
        Frequency at which THD error occurred.
    thd : float
        The THD value measured (in %).
    """

    def __init__(self, frequency, thd):
        self.frequency = frequency
        self.thd = thd
        self.base_message = thd_err_mesg.format(frequency, thd)
        self.message = mesg.format(self.base_message)


class CalibrationNFError(CalibrationError):
    """
    Exception raised when noise floor/SNR limits are violated.

    Parameters
    ----------
    frequency : float
        Frequency at which error occurred.
    snr : float
        Measured SNR value in dB.
    """

    def __init__(self, frequency, snr):
        self.frequency = frequency
        self.snr = snr
        self.base_message = nf_err_mesg.format(frequency, snr)
        self.message = mesg.format(self.base_message)


################################################################################
# Calibration routines
################################################################################
#: Unit levels are given in for each calibration `reference` (see
#: `BaseCalibration.get_level_unit`). A reference not listed here is its own unit
#: (e.g., `'dB re 1 Vrms'`, which `FlatCalibration.as_attenuation` uses).
LEVEL_UNITS = {
    # Levels are dB SPL (a microphone or speaker calibrated in pascals).
    'SPL': 'dB SPL',
    # Levels are dB re 1 Vrms (a passthrough, e.g. `FlatCalibration.unity`).
    'V': 'dB re 1 Vrms',
}


class BaseCalibration:
    '''
    Assumes that the system is linear for a given frequency

    Parameters
    ----------
    frequency : 1D array
        Frequencies that system sensitivity was measured at.
    sensitivity : 1D array
        Sensitivity of system in dB
    reference : {None, str}
        What the levels are relative to: `'SPL'` (dB SPL), `'V'` (dB re 1
        Vrms), another description of the unit (e.g., `'dB re 1 Vrms'`), or
        None if not specified. See `get_level_unit`.
    attrs : {None, dict}
        Information regarding the calibration (e.g., the filename the
        calibration was loaded from).
    '''
    def __init__(self, reference, attrs=None):
        self.attrs = attrs
        self.reference = reference
        if reference is not None:
            setattr(self, f'get_{reference.lower()}', self.get_db)

    def to_dict(self):
        '''
        The constructor arguments that rebuild this calibration, i.e.,
        `type(cal)(**cal.to_dict())` is equivalent to `cal`.

        psi saves this with the data, and psidata passes it back to the
        constructor when loading the data, so a subclass that takes more
        arguments must add them here.
        '''
        return {'reference': self.reference, 'attrs': self.attrs}

    def get_level_unit(self):
        '''
        Unit that levels requested with this calibration are in (e.g., `'dB
        SPL'`), for labeling them. None if the calibration does not say (its
        `reference` is None).
        '''
        if self.reference is None:
            return None
        return LEVEL_UNITS.get(self.reference, self.reference)

    def _get_db(self, frequency, voltage):
        sensitivity = self.get_sens(frequency)
        return util.db(voltage) + sensitivity

    def get_db(self, *args):
        '''
        Convert voltage into dB re reference unit for calibration (e.g., dB
        SPL).

        This function accepts one or two arguments. If one argument is
        provided, it must be a series or dataframe. For the series, the index
        must be frequency (in Hz). For the dataframe, the columns must be
        frequency (in Hz). This plays well with the output of other functions
        in this module (e.g., `~util.psd_df`).

        If two arguments are provided, the first argument must be frequency and
        the second voltage.
        '''
        if len(args) == 1:
            if isinstance(args[0], pd.DataFrame):
                frequency = args[0].columns.values
                voltage = args[0].values
                db = self._get_db(frequency, voltage)
                return pd.DataFrame(db, index=args[0].index,
                                    columns=args[0].columns)
            elif isinstance(args[0], pd.Series):
                frequency = args[0].index.values
                voltage = args[0].values
                db = self._get_db(frequency, voltage)
                return pd.Series(db, index=args[0].index)
            else:
                raise ValueError('Unsupported input arguments')
        elif len(args) == 2:
            return self._get_db(*args)
        else:
            raise ValueError('Unsupported input arguments')

    def get_sf(self, frequency, level, attenuation=0):
        sensitivity = self.get_sens(frequency)
        vdb = level - sensitivity + attenuation
        return 10**(vdb/20.0)

    def get_spectrum_sf(self, frequency, power, level, attenuation=0):
        '''
        RMS voltage at which a sound with the power spectrum `power` plays at
        `level` overall.

        `get_sf` gives the RMS for a tone. A broadband sound (e.g., speech) at
        the same RMS plays at a level that depends on how its power is spread
        across frequencies where the sensitivity differs (e.g., a speaker
        10 dB more efficient at 300 Hz than at 1 kHz plays speech, most of
        whose power is below 1 kHz, about that much louder than a 1 kHz
        tone). This weights the calibration by the sound's spectrum. With a
        flat calibration it equals `get_sf`.

        Parameters
        ----------
        frequency : array
            Frequencies (Hz) of `power` (e.g., the band centers from
            `psiaudio.util.band_power`).
        power : array
            Power of the sound at each frequency, in any unit (only the
            relative power matters). Frequencies without power are ignored.
        level : float
            Overall level (in the calibration's unit, e.g., dB SPL).
        attenuation : float
            As for `get_sf`.
        '''
        power = np.asarray(power, dtype=float)
        if not (power > 0).any():
            raise ValueError('The spectrum has no power')
        # Level of the sound at 1 Vrms
        level_1v = self.get_spectrum_level(frequency, power / power.sum())
        return float(10 ** ((level - level_1v + attenuation) / 20))

    def get_spectrum_level(self, frequency, power):
        '''
        Level of a sound with the power spectrum `power`.

        The power at each frequency is weighted by the sensitivity there and
        summed (for a linear system, the squared pressures of the components
        add). Frequencies outside the calibrated range (e.g., a sound's DC
        offset or rumble, below nearly any calibration) take the sensitivity
        at the nearest calibrated one, as `get_sens` refuses them.

        Parameters
        ----------
        frequency : array
            Frequencies (Hz) of `power`.
        power : array
            Power (V^2) of the sound at each frequency (e.g., the mean square
            in a band). Frequencies without power are ignored, so they need
            not be calibrated.

        Returns
        -------
        level : float
            Level in the calibration's unit (e.g., dB SPL). -inf if there is
            no power.
        '''
        frequency = np.asarray(frequency, dtype=float)
        power = np.asarray(power, dtype=float)
        m = power > 0
        frequency = self.clip_to_calibrated(frequency[m])
        sens = np.asarray(self.get_sens(frequency), dtype=float)
        with np.errstate(divide='ignore'):
            return float(10 * np.log10(np.sum(power[m] * 10 ** (sens / 10))))

    def clip_to_calibrated(self, frequency):
        '''
        `frequency` clipped to the calibrated range (unchanged for a
        calibration that does not vary with frequency).
        '''
        cal_frequency = getattr(self, 'frequency', None)
        if cal_frequency is None:
            return frequency
        return np.clip(frequency, np.min(cal_frequency), np.max(cal_frequency))

    def get_attenuation(self, frequency, voltage, level):
        return self.get_db(frequency, voltage)-level

    def get_gain(self, frequency, level, attenuation=0):
        return util.db(self.get_sf(frequency, level, attenuation))

    def set_fixed_gain(self, fixed_gain):
        self.fixed_gain = fixed_gain

    def get_sens(self, frequency):
        raise NotImplementedError

    def get_level(self, voltage, frequency=1e3):
        '''
        Returns level in calibrated units (e.g., Pascals if reference is SPL).
        '''
        sensitivity = self.get_sens(frequency)
        if self.reference == 'SPL':
            return voltage * util.dbtopa(sensitivity)
        elif self.reference in (None, 'V'):
            return voltage * util.dbi(sensitivity)
        else:
            raise ValueError(f'Unrecognized reference: {self.reference}')


class FlatCalibration(BaseCalibration):
    """
    Calibration that assumes a flat sensitivity profile across frequencies.
    """

    @property
    def _get_mv_pa(self):
        return util.dbi(self.sensitivity) * 1e3

    @classmethod
    def unity(cls):
        '''
        Passthrough calibration allowing signal level to be specified in Vrms
        (a level of 0 dB re 1 Vrms is 1 Vrms).
        '''
        return cls(sensitivity=0, reference='V')

    @classmethod
    def from_pascals(cls, magnitude, vrms=1, **kwargs):
        '''
        Generates a calibration object based on the recorded value (in Pascals)

        Parameters
        ----------
        frequency : array-like
            List of freuquencies (in Hz)
        magnitude : array-like
            List of magnitudes (e.g., speaker output in Pa) for the specified
            RMS voltage.
        vrms : float
            RMS voltage (in Volts)

        Additional kwargs are passed to the class initialization.
        '''
        sensitivity = util.db(vrms) - util.db(magnitude) - util.db(20e-6)
        return cls(sensitivity=sensitivity, **kwargs)

    @classmethod
    def from_db(cls, level, vrms=1, **kwargs):
        '''
        Generates a calibration object based on the recorded level (in dB)

        Parameters
        ----------
        levels : array-like
            List of magnitudes in dB re desired unit (e.g., speaker output in
            SPL) for the specified RMS voltage.
        vrms : float
            RMS voltage (in Volts)

        Additional kwargs are passed to the class initialization.
        '''
        sensitivity = level - util.db(vrms)
        return cls(sensitivity=sensitivity, **kwargs)

    @classmethod
    def from_mv_pa(cls, mv_pa, **kwargs):
        '''
        This converts sensitivity to dB SPL per V
        '''
        sens = util.db(1 / (mv_pa * 1e-3)) - util.db(20e-6)
        return cls(sensitivity=sens, reference='SPL', **kwargs)

    def to_mv_pa(self):
        return 1e3 / util.dbi(self.sensitivity + util.db(20e-6))

    @classmethod
    def as_attenuation(cls, vrms=1, **kwargs):
        '''
        Allows levels to be specified in dB attenuation (0 dB is `vrms`).
        '''
        return cls.from_db(0, vrms, reference=f'dB re {vrms:g} Vrms', **kwargs)

    @classmethod
    def from_spl(cls, spl, vrms=1, **kwargs):
        sensitivity = spl - util.db(vrms)
        return cls(sensitivity, reference='SPL', **kwargs)

    def __init__(self, sensitivity, fixed_gain=0, reference=None, attrs=None):
        super().__init__(reference, attrs)
        self.sensitivity = sensitivity
        self.fixed_gain = fixed_gain

    def to_dict(self):
        return {**super().to_dict(), 'sensitivity': self.sensitivity,
                'fixed_gain': self.fixed_gain}

    def get_sens(self, frequency):
        sens = self.sensitivity-self.fixed_gain
        if np.iterable(frequency):
            return np.full_like(frequency, fill_value=sens, dtype=np.double)
        return sens

    def get_mean_sf(self, flb, fub, spl, attenuation=0):
        return self.get_sf(flb, spl)


class BaseFrequencyCalibration(BaseCalibration):
    """
    Base class for calibrations that vary over frequencies.
    """

    @classmethod
    def from_pascals(cls, frequency, magnitude, vrms=1, **kwargs):
        '''
        Generates a calibration object based on the recorded value (in Pascals)

        Parameters
        ----------
        magnitude : array-like
            List of magnitudes (e.g., speaker output in Pa) for the specified
            RMS voltage.
        frequency : {None, array-like}
            List of frequencies (in Hz)
        vrms : float
            RMS voltage (in Volts)

        Additional kwargs are passed to the class initialization.
        '''
        sensitivity = util.db(vrms) - util.db(magnitude) - util.db(20e-6)
        return cls(frequency, sensitivity, **kwargs)

    @classmethod
    def from_db(cls, frequency, level, vrms=1, **kwargs):
        '''
        Generates a calibration object based on the recorded level in dB re.
        reference.

        Parameters
        ----------
        frequency : array-like
            List of frequencies (in Hz)
        level : array-like
            List of magnitudes in dB re. reference (e.g., speaker output in
            SPL) for the specified RMS voltage.
        vrms : float
            RMS voltage (in Volts)

        Additional kwargs are passed to the class initialization.
        '''
        sensitivity = level - util.db(vrms)
        return cls(frequency=frequency, sensitivity=sensitivity, **kwargs)

    @classmethod
    def from_spl(cls, frequency, spl, vrms=1, **kwargs):
        return cls.from_db(frequency, spl, vrms, reference='SPL', **kwargs)


class InterpCalibration(BaseFrequencyCalibration):
    '''
    Use when calibration is not flat (i.e., uniform) across frequency.

    Parameters
    ----------
    frequency : array-like, Hz
        Calibrated frequencies (in Hz)
    sensitivity : array-like, dB(V/Pa)
        Sensitivity at calibrated frequency in dB(V/Pa) assuming 1 Vrms and 0 dB
        gain.  If you have sensitivity in V/Pa, just pass it in as
        20*np.log10(sens).
    fixed_gain : float
        Fixed gain of the input or output.  The sensitivity is calculated using
        a gain of 0 dB, so if the input (e.g. a microphone preamp) or output
        (e.g. a speaker amplifier) adds a fixed gain, this needs to be factored
        into the calculation.

        For input calibrations, the gain must be negative (e.g. if the
        microphone amplifier is set to 40 dB gain, then provide -40 as the
        value).
    '''
    def __init__(self, frequency, sensitivity, fixed_gain=0, phase=None,
                 reference=None, attrs=None):
        super().__init__(reference, attrs)
        self.frequency = np.asarray(frequency).round(2)
        self.sensitivity = np.asarray(sensitivity)
        self.fixed_gain = fixed_gain
        self._interp = interp1d(frequency, sensitivity, 'linear',
                                bounds_error=False, fill_value='extrapolate')
        if phase is not None:
            self.phase = np.asarray(phase)
            self._interp_phase = interp1d(frequency, phase, 'linear',
                                          bounds_error=False,
                                          fill_value='extrapolate')
        else:
            self.phase = None
            self._interp_phase = None

    def to_dict(self):
        return {**super().to_dict(), 'frequency': self.frequency,
                'sensitivity': self.sensitivity,
                'fixed_gain': self.fixed_gain, 'phase': self.phase}

    def get_sens(self, frequency):
        # Since sensitivity is in dB(V), subtracting fixed_gain from
        # sensitivity will *increase* the sensitivity of the system.
        frequency = np.asarray(frequency, dtype=self.frequency.dtype)
        f_min = self.frequency.min()
        f_max = self.frequency.max()
        m = (frequency < f_min) | (frequency > f_max)
        if m.any():
            raise ValueError('Requested range has some uncalibrated frequencies. '
                             f'Requested {frequency[m]} Hz. Calibrated {f_min} to {f_max} Hz.')
        return self._interp(frequency)-self.fixed_gain

    def get_phase(self, frequency):
        if self._interp_phase is None:
            raise ValueError('No phase correction data available')
        return self._interp_phase(frequency)

    @fast_cache
    def make_eq_filter(self, fs, fl=None, fh=None, window='hann', ntaps=1001,
                       max_correction=30, target_level=80, target_rms=1):
        '''
        Generate a FIR filter that can be used to equalize a waveform

        Parameters
        ----------
        target_level : {None, float}
            If None, FIR filter is configured so that

        Returns
        -------
        '''
        if fl is None:
            fl = self.frequency.min()
        if fh is None:
            fh = self.frequency.max()

        freq = np.arange(fl, fh+1)

        if target_level is None:
            sf_ref = self.get_mean_sf(fl, fh, 80)
            sf_actual = self.get_sf(freq, 80)
            sf = sf_ref / sf_actual
        else:
            sf = self.get_sf(freq, target_level - util.db(target_rms))

        if max_correction is not None:
            sf = apply_max_correction(sf, max_correction)

        if fl == 1:
            freq = np.concatenate(([0], freq))
            sf = np.concatenate(([0], sf))
        elif fl > 1:
            freq = np.concatenate(([0, fl-1], freq))
            sf = np.concatenate(([0, 0], sf))

        if fh == ((fs / 2) - 1):
            freq = np.concatenate((freq, [fs/2]))
            sf = np.concatenate((sf, [0]))
        if fh < ((fs / 2) - 1):
            freq = np.concatenate((freq, [fh+1, fs/2]))
            sf = np.concatenate((sf, [0, 0]))

        filt = signal.firwin2(ntaps, freq=freq, gain=sf, window=window, fs=fs)
        zi = signal.lfilter_zi(filt, [1])
        return filt, zi

    def get_mean_sf(self, flb, fub, level, attenuation=0):
        frequencies = np.arange(flb, fub)
        sf = self.get_sf(frequencies, level)
        if (flb < self.frequency.min()) or (fub > self.frequency.max()):
            f_min = self.frequency.min()
            f_max = self.frequency.max()
            raise ValueError('Requested range has some uncalibrated frequencies. '
                             f'Requested {flb} to {fub} Hz. Calibrated {f_min} to {f_max} Hz.')

        sf_mean = sf.mean(axis=0)
        return sf_mean


class PointCalibration(BaseFrequencyCalibration):
    """
    Calibration class based on discrete measured points.

    Use when interpolation between specified frequencies is not desired.

    Parameters
    ----------
    frequency : array_like
        Calibrated frequencies (in Hz).
    sensitivity : array_like
        Sensitivity values at calibrated frequencies.
    fixed_gain : float, optional
        Fixed system gain, by default 0.
    reference : str, optional
        Unit reference for calibration.
    attrs : dict, optional
        Additional metadata/attributes.
    """

    def __init__(self, frequency, sensitivity, fixed_gain=0, reference=None,
                 attrs=None):
        super().__init__(reference, attrs)
        if np.isscalar(frequency):
            frequency = [frequency]
        if np.isscalar(sensitivity):
            sensitivity = [sensitivity]
        self.frequency = np.array(frequency)
        self.sensitivity = np.array(sensitivity)
        self.fixed_gain = fixed_gain

        # Needed to enable vectorizing instance methods. The decorator approach
        # does not work.
        self.get_sens = np.vectorize(self._get_sens)

    def to_dict(self):
        return {**super().to_dict(), 'frequency': self.frequency,
                'sensitivity': self.sensitivity,
                'fixed_gain': self.fixed_gain}

    def _get_sens(self, frequency):
        try:
            i = np.flatnonzero(np.equal(self.frequency, frequency))[0]
            return self.sensitivity[i]-self.fixed_gain
        except IndexError:
            log.debug('Calibrated frequencies are %r', self.frequency)
            raise CalibrationError(f'{frequency} Hz not calibrated')

    def get_mean_sf(self, flb, fub, level, attenuation=0):
        raise ValueError('Not implemented for PointCalibration')

    def get_spectrum_level(self, frequency, power):
        raise CalibrationError(
            'A PointCalibration has no sensitivity between its frequencies '
            'to weight a spectrum by. Set the level at one of its '
            'frequencies instead (e.g., with calibration_frequency).')


if __name__ == '__main__':
    import doctest
    doctest.testmod()


################################################################################
# Example calibrations
################################################################################
def load_demo_starship():
    cal_file = resources.files('psiaudio.resources') / 'starship_cal.csv'
    with resources.as_file(cal_file) as fh:
        cal = pd.read_csv(fh)
        return InterpCalibration(cal['freq'], cal['SPL'], phase=cal['phase'])
