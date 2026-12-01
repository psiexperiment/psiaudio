import logging
log = logging.getLogger(__name__)

from collections import deque
from copy import copy
from functools import wraps
from threading import Event

import numpy as np
import pandas as pd
from scipy import signal

from . import util


################################################################################
# PipelineData
################################################################################
def normalize_index(index, ndim):
    """
    Expands an index into the same dimensionality as the array.

    Parameters
    ----------
    index : {Ellipsis, None, slice, tuple, int, list, np.ndarray}
        Index to normalize.
    ndim : int
        The dimension of the object that is being indexed.

    Returns
    -------
    norm_index : tuple
        The expanded index.

    Raises
    ------
    IndexError
        If 2D indexing is attempted or more than one Ellipsis is provided.
    ValueError
        If an unrecognized index type is encountered.
    """
    if index is np.newaxis:
        return tuple([np.newaxis] + [slice(None) for i in range(ndim)])
    if index is Ellipsis:
        return tuple(slice(None) for i in range(ndim))
    if isinstance(index, (slice, int)):
        return tuple([index] + [slice(None) for i in range(ndim - 1)])
    if isinstance(index, np.ndarray) and index.all():
        # The numpy test routines seem to like passing in ND arrays that are
        # all True
        return tuple(slice(None) for i in range(ndim))

    # If we've made it this far, we now have an indexing tuple.

    # Capture edge-case where we are dealing with `x[[n]]`. First, check to see
    # if it's an array (e.g., a boolean mask).
    if isinstance(index, np.ndarray):
        if index.ndim > 1:
            raise IndexError('PipelineData does not support 2D indexing')
        index = index.tolist()
    if isinstance(index, list):
        index = (np.s_[index],)

    n_ellipsis = sum(int(i is Ellipsis) for i in index)
    if n_ellipsis > 1:
        raise IndexError('More than one ... not supported')

    # Update for the number of new dimensions we are adding
    ndim += sum(int(i is np.newaxis) for i in index)

    norm_index = []
    for i in index:
        if isinstance(i, (slice, int, list)):
            norm_index.append(i)
        elif i is np.newaxis:
            norm_index.append(np.newaxis)
        elif i is Ellipsis:
            for _ in range(ndim - len(index) + 1):
                norm_index.append(slice(None))
        else:
            raise ValueError('Unrecognized index type')

    # Tack on remaining dimensions
    for _ in range(ndim - len(norm_index)):
        norm_index.append(slice(None))

    return tuple(norm_index)


class PipelineData(np.ndarray):
    """
    A specialized ndarray subclass for audio and physiological data.

    PipelineData maintains metadata such as sampling rate, starting sample,
    channel labels, and epoch-specific metadata across common NumPy operations.

    Attributes
    ----------
    fs : float
        Sampling rate in Hz.
    s0 : int
        Starting sample number of this segment.
    t0 : float
        Starting time in seconds.
    s_end : int
        Ending sample number (exclusive).
    t_end : float
        Ending time in seconds (exclusive).
    channel : list or None
        Channel labels or identifiers.
    metadata : dict or list of dicts
        Metadata associated with the data. If 3D (epochs), metadata is a list
        of dictionaries, one per epoch.
    """

    @property
    def t(self):
        """Array of timestamps for each sample."""
        return np.arange(self.s0, self.s0 + self.n_time) / self.fs

    @property
    def n_time(self):
        """Number of time samples."""
        return self.shape[-1]

    @property
    def duration(self):
        """Duration of segment in seconds."""
        return self.n_time / self.fs

    @property
    def n_channels(self):
        """Number of channels."""
        return 1 if self.ndim == 1 else self.shape[-2]

    @property
    def n_epochs(self):
        """Number of epochs (None if 1D or 2D)."""
        if self.ndim < 3:
            return None
        else:
            return self.shape[-3]

    def __new__(cls, arr, fs, s0=0, channel=None, metadata=None):
        """
        Create a new PipelineData object.

        Parameters
        ----------
        arr : array_like
            The data to wrap.
        fs : float
            Sampling rate.
        s0 : int, optional
            Starting sample index.
        channel : list, optional
            List of channel names.
        metadata : dict or list, optional
            Metadata associated with the segments.
        """
        obj = np.asarray(arr).view(cls)
        obj.fs = fs
        obj.s0 = s0
        obj.t0 = s0 / fs
        obj.s_end = s0 + obj.shape[-1]
        obj.t_end = obj.s_end / fs

        if obj.ndim <= 2:
            if metadata is None:
                metadata = {}
        if obj.ndim > 1:
            if channel is None:
                channel = [None for i in range(obj.shape[-2])]
            elif len(channel) != obj.shape[-2]:
                raise ValueError(f'Length of channel must be {obj.shape[-2]}. Got {channel}.')
        if  obj.ndim > 2:
            if metadata is None:
                metadata = [{} for i in range(obj.shape[-3])]
            elif len(metadata) != obj.shape[-3]:
                raise ValueError(f'Length of metadata must be {obj.shape[-3]}')

        obj.channel = channel
        obj.metadata = metadata
        return obj

    def __getitem__(self, s):
        """
        Slice the data and update metadata accordingly.
        """
        obj = super().__getitem__(s)

        # This is to address the `astype` which seems to call __getitem__
        if isinstance(s, PipelineData):
            return obj

        # This will be the case when s is just an integer, not a slice.
        if not hasattr(obj, 'metadata'):
            return obj

        # Now, figure out the operations on our dimensions
        s = normalize_index(s, self.ndim)

        # Since np.newaxis is None, we need a different placeholder to indicate
        # that we have a no-op. We need to know whether a new axis was added so
        # that we can properly adjust the channel or metadata on the array.
        skip = object()
        if len(s) == 1:
            epoch_slice, channel_slice, (time_slice,) = skip, skip, s
        elif len(s) == 2:
            epoch_slice, (channel_slice, time_slice,) = skip, s
        elif len(s) == 3:
            epoch_slice, channel_slice, time_slice = s

        if isinstance(time_slice, int):
            # Before we implement this, we need to have some way of tracking
            # dimensionality (e.g., if ndim=1, what dimension has been
            # preserved, time, channel, etc.?).
            raise NotImplementedError
            obj.s0 += time_slice
        elif time_slice is np.newaxis:
            raise IndexError('Pipeline data cannot be recast this way')
        elif isinstance(time_slice, list):
            if not np.all(time_slice):
                raise ValueError('Cannot slice time using fancy indexing')
        else:
            if time_slice.start is not None:
                if time_slice.start > 0:
                    obj.s0 += time_slice.start
                elif time_slice.start < 0:
                    obj.s0 = self.s0 + self.n_time + time_slice.start
            if time_slice.step is not None:
                obj.fs /= time_slice.step

        if channel_slice is np.newaxis:
            if not isinstance(obj.channel, list):
                obj.channel = [obj.channel]
            elif len(obj.channel) != 1:
                raise ValueError('Too many channels')
        elif channel_slice is not skip:
            if isinstance(channel_slice, list):
                obj.channel = [obj.channel[s] for s in channel_slice]
            elif isinstance(channel_slice, (int, slice)):
                obj.channel = obj.channel[channel_slice]
            else:
                raise ValueError(f'Unrecognized channel slice {channel_slice}')

        if epoch_slice is np.newaxis:
            if not isinstance(obj.metadata, list):
                obj.metadata = [obj.metadata]
            elif len(obj.metadata) != 1:
                raise ValueError('Too many entries for metadata')
        elif epoch_slice is not skip:
            if isinstance(epoch_slice, list):
                obj.metadata = np.array(obj.metadata)[epoch_slice].tolist()
            elif isinstance(epoch_slice, (int, slice)):
                obj.metadata = obj.metadata[epoch_slice]
            else:
                raise ValueError(f'Unrecognized epoch slice {epoch_slice}')

        return obj

    def __array_finalize__(self, obj):
        """
        Set attributes on new PipelineData objects created through NumPy
        machinery (e.g., views, ufuncs).
        """
        if obj is None: return
        self.fs = getattr(obj, 'fs', None)
        self.s0 = getattr(obj, 's0', None)
        self.t0 = getattr(obj, 't0', None)
        self.t_end = getattr(obj, 't_end', None)

        self.metadata = copy(getattr(obj, 'metadata', {}))
        self.channel = copy(getattr(obj, 'channel', None))
        if self.channel is None and self.ndim > 1:
            self.channel = [None for i in range(self.shape[-2])]

    def mean(self, axis=None, *args, **kwargs):
        """
        Calculate mean and update metadata.

        Parameters
        ----------
        axis : {None, int, str}
            Axis along which to compute the mean. Can be 'time', 'channel', or
            'epoch'.
        """
        dim, axis = dim_axis(axis)
        if axis == -1:
            n = self.shape[-1]
            result = super().mean(axis, *args, **kwargs)
            result.fs /= n
            result.s0 /= n
            return result
        elif axis == -2:
            result = super().mean(axis, *args, **kwargs)
            result.channel = 'average'
            return result
        elif axis == -3:
            result = super().mean(axis, *args, **kwargs)
            result.metadata = None
            return result

    def __repr__(self):
        return str(self)

    def __str__(self):
        result = f'Pipeline > s: {self.s0} to {self.s0+self.n_time}, ' \
            f'fs: {self.fs}, channel: {self.channel}, shape: {self.shape}'
        return result

    def add_metadata(self, key, value):
        """
        Add a key-value pair to metadata.

        Parameters
        ----------
        key : str
            Metadata key.
        value : object
            Metadata value.
        """
        if self.ndim > 2:
            for md in self.metadata:
                md[key] = value
        else:
            self.metadata[key] = value


def ensure_dim(arrays, dim):
    """
    Ensure that arrays have the required dimensionality for a given operation.

    Parameters
    ----------
    arrays : list of np.ndarray
        Arrays to check and reshape.
    dim : {'channel', 'epoch'}
        Target dimension type.

    Returns
    -------
    reshaped_arrays : list of np.ndarray
    """
    ndim = arrays[0].ndim
    if dim == 'channel' and ndim == 1:
        s = np.s_[np.newaxis, :]
    elif dim == 'epoch' and ndim == 1:
        s = np.s_[np.newaxis, np.newaxis, :]
    elif dim == 'epoch' and ndim == 2:
        s = np.s_[np.newaxis, :, :]
    else:
        s = np.s_[:]
    return [a[s] for a in arrays]


def dim_axis(axis):
    """
    Map semantic axis names to integer indices.

    Parameters
    ----------
    axis : {int, str}
        Axis identifier ('time', 'channel', 'epoch' or -1, -2, -3).

    Returns
    -------
    dim : str
        Semantic name ('time', 'channel', 'epoch').
    axis : int
        Integer index.
    """
    if axis == 'time':
        axis, dim = -1, 'time'
    if axis == 'channel':
        axis, dim = -2, 'channel'
    if axis == 'epoch':
        axis, dim = -3, 'epoch'
    elif axis == -1:
        dim = 'time'
    elif axis == -2:
        dim = 'channel'
    elif axis == -3:
        dim = 'epoch'
    else:
        raise ValueError(f'Axis not supported. Got {axis}')
    return dim, axis


def concat(arrays, axis=-1):
    """
    Concatenate PipelineData objects while preserving metadata.

    Parameters
    ----------
    arrays : list of PipelineData
        List of data segments to concatenate.
    axis : {int, str}
        Axis along which to concatenate.

    Returns
    -------
    concatenated : PipelineData
    """
    dim, axis = dim_axis(axis)

    is_pipeline_data = [isinstance(a, PipelineData) for a in arrays]
    if not any(is_pipeline_data):
        return np.concatenate(arrays, axis=axis)
    if not all(is_pipeline_data):
        raise ValueError('Cannot concatenate pipeline and non-pipeline data')

    arrays = ensure_dim(arrays, dim)

    # Do consistency checks to ensure we can properly concatenate
    base_arr = arrays[0]
    for a in arrays[1:]:
        if a.ndim != base_arr.ndim:
            raise ValueError('Cannot concatenate inputs with different ndim')

    # First, make sure sampling rates match. We simply cannot deal with
    # variable sampling rates no matter what concat dimension we have.
    fs = base_arr.fs
    for a in arrays[1:]:
        if a.fs != base_arr.fs:
            raise ValueError('Cannot concatenate inputs with different sampling rates')

    # If we are concatenating across time, we need to make sure that we have
    # contiguous chunks of data.
    s0 = base_arr.s0
    if dim == 'time':
        current_s0 = s0 + arrays[0].shape[-1]
        for a in arrays[1:]:
            if a.s0 != current_s0:
                raise ValueError(f'first sample of each array is not aligned (expected {current_s0}, found {a.s0})')
            current_s0 += a.shape[-1]

    if dim != 'channel':
        channel = base_arr.channel
        for a in arrays[1:]:
            if a.channel != channel:
                raise ValueError(f'Cannot concatenate inputs with different channels. Expected {channel}, found {a.channel}.')
    else:
        channel = [c for array in arrays for c in array.channel]

    if dim != 'epoch':
        metadata = base_arr.metadata
        for a in arrays[1:]:
            if a.metadata != metadata:
                raise ValueError(f'Cannot concatenate inputs with different metadata. Expected {metadata}. Found {a.metadata}.')
    else:
        metadata = []
        for a in arrays:
            if a.ndim >= 3:
                metadata.extend(a.metadata)
            else:
                metadata.append(a.metadata)

    result = np.concatenate(arrays, axis=axis)
    return PipelineData(result, fs=fs, s0=s0, channel=channel, metadata=metadata)


################################################################################
# Events
################################################################################
class Events:
    """
    Collection of events occurring over a given time span.

    Maintains a DataFrame of events with timestamps and provides methods for
    sub-selecting events based on time or sample ranges.

    Attributes
    ----------
    events : pd.DataFrame
        DataFrame with columns 'event', 'sample', and 'ts'.
    start : int
        Start sample of the collection range.
    end : int
        End sample of the collection range.
    fs : float
        Sampling rate.
    t_start : float
        Start time in seconds.
    t_end : float
        End time in seconds.
    """

    def __init__(self, events, start, end, fs):
        """
        Parameters
        ----------
        events : list of tuples or pd.DataFrame
            Each tuple must be (event_name, sample_time).
        start : int
            Starting sample of the detection range (inclusive).
        end : int
            Ending sample of the detection range (exclusive).
        fs : float
            Sampling rate of data.
        """
        if isinstance(events, pd.DataFrame):
            self.events = events
        else:
            self.events = pd.DataFrame(events, columns=['event', 'sample'])
        self.events['ts'] = self.events['sample'] / fs
        self.start = start
        self.end = end
        self.fs = fs
        self.t_start = start / fs
        self.t_end = end / fs

    def __str__(self):
        return f'Events (n={len(self.events)} between {self.start} and {self.end}, fs={self.fs})'

    def __repr__(self):
        return f'<{self}>'

    def get_range_samples(self, start, end):
        """
        Return a new Events instance for the specified sample range.

        Parameters
        ----------
        start : int
            Starting sample.
        end : int
            Ending sample.
        """
        if (start < self.start) or (end > self.end):
            raise ValueError('Invalid range')
        m = (self.events['sample'] >= start) & (self.events['sample'] < end)
        return Events(self.events[m], start, end, self.fs)

    def get_range(self, lb, ub):
        """
        Return a new Events instance for the specified time range (in seconds).

        Parameters
        ----------
        lb : float
            Lower bound (seconds).
        ub : float
            Upper bound (seconds).
        """
        if self.fs is None:
            raise ValueError('Unknown sampling rate. Use `get_range_samples`.')
        start = int(np.round(lb * self.fs))
        end = int(np.round(ub * self.fs))
        return self.get_range_samples(start, end)

    def get_latest_samples(self, lb, ub=0):
        """
        Return events relative to the end of the collection range.

        Parameters
        ----------
        lb : int
            Offset from end for lower bound.
        ub : int, optional
            Offset from end for upper bound.
        """
        start = lb + self.end
        end = ub + self.end
        return self.get_range_samples(start, end)

    def get_latest(self, lb, ub=0):
        """
        Return events relative to the end of the collection range (in seconds).

        Parameters
        ----------
        lb : float
            Offset from end (seconds).
        ub : float, optional
            Offset from end (seconds).
        """
        if self.fs is None:
            raise ValueError('Unknown sampling rate. Use `get_latest_samples`.')
        lb = int(np.round(lb * self.fs))
        ub = int(np.round(ub * self.fs))
        return self.get_latest_samples(lb, ub)

    @property
    def range_samples(self):
        """Number of samples in the range."""
        return self.end - self.start

    @property
    def t0(self):
        """Starting time of the range."""
        return self.start / self.fs

    def rate(self):
        """Calculate event rate (events per second)."""
        if self.range_samples == 0:
            return 0
        return len(self.events) / self.range_samples * self.fs


def combine_events(events):
    """
    Combine multiple Events collections into one.

    Parameters
    ----------
    events : list of Events
        Collections must be contiguous in time.
    """
    s0 = events[0].end
    for ed in events[1:]:
        if ed.start != s0:
            raise ValueError(f'Times of each Events collection are not aligned (expected {s0}, found {ed.start})')
        s0 = ed.end
        if ed.fs != events[0].fs:
            raise ValueError('Cannot concatenate Events with different sampling rates')

    return Events(
        pd.concat(ed.events for ed in events),
        events[0].start,
        events[-1].end,
        events[0].fs
    )


################################################################################
# Generic
################################################################################
def coroutine(func):
    """Decorator to auto-start a coroutine."""
    @wraps(func)
    def start(*args, **kwargs):
        cr = func(*args, **kwargs)
        next(cr)
        return cr
    return start


@coroutine
def broadcast(*targets):
    """
    Send incoming data to multiple targets.

    Parameters
    ----------
    *targets : callables
        Targets to receive data.
    """
    while True:
        data = (yield)
        for target in targets:
            target(data)


@coroutine
def transform(function, target):
    """
    Apply a function to incoming data and send result to target.

    Parameters
    ----------
    function : callable
        Transformation to apply.
    target : callable
        Recipient of transformed data.
    """
    while True:
        data = (yield)
        target(function(data))


################################################################################
# Continuous data pipeline
################################################################################
@coroutine
def rms(fs, duration, target):
    """
    Calculate RMS over fixed duration blocks.

    Parameters
    ----------
    fs : float
        Sampling rate.
    duration : float
        Duration of window for RMS calculation.
    target : callable
        Target to receive RMS values.
    """
    n = int(round(fs * duration))
    data = [(yield)]
    samples = sum(d.shape[-1] for d in data)

    while True:
        if samples >= n:
            data = concat(data, axis=-1)
            n_blocks = data.shape[-1] // n
            n_samples = n_blocks * n

            shape = list(data.shape[:-1]) + [n_blocks, n]
            d = data[..., :n_samples]
            d.shape = shape
            result = np.mean(d ** 2, axis=-1) ** 0.5

            target(result)
            d = data[..., n_samples:]
            samples = d.shape[-1]
            data = [d]

        data.append((yield))
        samples += data[-1].shape[-1]


@coroutine
def rms_band(fs, fl, fh, duration, target):
    """
    Calculate RMS within a specific frequency band.

    Parameters
    ----------
    fs : float
        Sampling rate.
    fl : float
        Lower frequency bound.
    fh : float
        Upper frequency bound.
    duration : float
        Duration for calculation.
    target : callable
        Recipient of RMS results.
    """
    n = int(round(fs * duration))
    data = [(yield)]
    samples = sum(d.shape[-1] for d in data)

    fs = data[0].fs
    s0 = 0
    rms_fs = fs / n
    freq = np.fft.rfftfreq(n, 1/fs)
    fli = np.argmin(np.abs(freq-fl))
    fhi = np.argmin(np.abs(freq-fh))

    while True:
        if samples >= n:
            data = concat(data, axis=-1)
            n_blocks = data.shape[-1] // n
            n_samples = n_blocks * n

            shape = list(data.shape[:-1]) + [n_blocks, n]
            d = data[..., :n_samples]
            d.shape = shape
            log.info(d)

            d = signal.detrend(d, -1, 'linear')
            d_psd = util.psd(d, fs=fs)
            result = util.rms_rfft(d_psd[..., fli:fhi])
            result = PipelineData(result, fs=rms_fs, s0=s0)
            target(result)
            d = data[..., n_samples:]
            s0 += result.shape[-1]

            samples = d.shape[-1]
            data = [d]

        data.append((yield))
        samples += data[-1].shape[-1]


@coroutine
def iirfilter(fs, N, Wn, rp, rs, btype, ftype, target):
    """
    Apply an IIR filter to a continuous stream of data.

    Maintains filter state between chunks to avoid transients.

    Parameters
    ----------
    fs : float
        Sampling rate.
    N, Wn, rp, rs, btype, ftype : objects
        Arguments passed to `scipy.signal.iirfilter`.
    target : callable
        Recipient of filtered data.
    """
    b, a = signal.iirfilter(N, Wn, rp, rs, btype, ftype=ftype, fs=fs)
    if np.any(np.abs(np.roots(a)) > 1):
        raise ValueError('Unstable filter coefficients')

    # Initialize the state of the filter and scale it by y[0] to avoid a
    # transient.
    zi = signal.lfilter_zi(b, a)
    y = (yield)
    zo = zi * y[..., :1]

    while True:
        y_filt, zo = signal.lfilter(b, a, y, zi=zo, axis=-1)
        if isinstance(y, PipelineData):
            y_filt = PipelineData(y_filt, y.fs, y.s0)
        target(y_filt)
        y = (yield)


@coroutine
def blocked(block_size, target):
    """
    Emit data in fixed-size blocks.

    Parameters
    ----------
    block_size : int
        Number of samples per block.
    target : callable
        Recipient of blocked data.
    """
    data = []
    n = 0

    while True:
        d = (yield)
        if d is Ellipsis:
            data = []
            target(d)
            continue

        n += d.shape[-1]
        data.append(d)
        if n >= block_size:
            merged = concat(data, axis=-1)
            while merged.shape[-1] >= block_size:
                block = merged[..., :block_size]
                target(block)
                merged = merged[..., block_size:]
            data = [merged]
            n = merged.shape[-1]


@coroutine
def capture_epoch(epoch_s0, epoch_samples, info, target, fs=None,
                  auto_send=False):
    """
    Coroutine to facilitate capture of a single epoch.

    Parameters
    ----------
    epoch_s0 : int
        Starting sample of epoch.
    epoch_samples : int
        Number of samples to capture.
    info : dict
        Metadata to be attached to the epoch.
    target : callable
        Recipient of the captured epoch (PipelineData).
    fs : float, optional
        Sampling rate.
    auto_send : bool, optional
        If True, send samples as they are acquired (partial epochs).
    """
    accumulated_data = []
    current_s0 = epoch_s0

    # Info may be shared among multiple pipeline components. Make a copy so
    # that we don't accidentally affect other pipeline components.
    info = info.copy()
    md = info.pop('metadata', {})

    while True:
        slb, data = (yield)
        samples = data.shape[-1]

        if current_s0 < slb:
            # We have missed the start of the epoch. Notify the callback of this
            m = 'Missed samples for epoch of %d samples starting at %d'
            log.warning(m, epoch_samples, epoch_s0)
            target(PipelineData([], fs=fs, s0=epoch_s0, metadata=md))
            break

        elif current_s0 <= (slb + samples):
            # The start of the epoch is somewhere inside `data`. Find the start
            # `i` and determine how many samples `d` to extract from `data`.
            # It's possible that data does not contain the entire epoch. In
            # that case, we just pull out what we can and save it in
            # `accumulated_data`. We then update start to point to the last
            # acquired sample `i+d` and update duration to be the number of
            # samples we still need to capture.
            i = int(round(current_s0 - slb))
            d = int(round(min(epoch_samples, samples - i)))
            c = data[..., i:i + d]

            # TODO: Not in love with this approach. I don't like the idea of
            # squashing md and info into existing metadata, but I don't want to
            # add additional attributes to PipelineData.
            if hasattr(c, 'metadata'):
                c.metadata.update(md)
                c.metadata.update(info)

            accumulated_data.append(c)
            current_s0 += d
            epoch_samples -= d

            if auto_send:
                # TODO: Not tested
                accumulated_data = concat(accumulated_data, axis=-1)
                target(accumulated_data)
                accumulated_data = []
                if epoch_samples == 0:
                    break

            elif epoch_samples == 0:
                data = concat(accumulated_data, axis=-1)
                target(data)
                break


@coroutine
def extract_epochs(fs, queue, epoch_size, target, buffer_size=0,
                   empty_queue_cb=None, removed_queue=None, prestim_time=0,
                   poststim_time=0, source_complete=None):
    """
    Extract epochs from an incoming stream of data based on trigger times.

    Parameters
    ----------
    fs : float
        Sampling rate.
    queue : deque
        Queue of epoch requests (dictionaries with 't0' and optional 'metadata').
    epoch_size : float or None
        Size of epoch in seconds. If None, requests must have 'duration'.
    target : callable
        Recipient of extracted epochs (as PipelineData).
    buffer_size : float
        Look-back buffer size in seconds.
    empty_queue_cb : callable, optional
        Called when queue is empty and all epochs are captured.
    removed_queue : deque, optional
        Queue of requests to cancel.
    prestim_time : float
        Time before t0 to include in epoch.
    poststim_time : float
        Time after epoch_size to include.
    source_complete : Event, optional
        If set, signals that no more stimuli will be added to the queue.
    """
    tlb = 0
    # This tracks the epochs that we are looking for. The key will be a
    # two-element tuple. key[0] is the starting time of the epoch to capture
    # and key[1] is a universally unique identifier. The key may be None, in
    # which case, you will not have the ability to capture two different epochs
    # that begin at the exact same time.
    epoch_coroutines = {}

    # Maintain a buffer of prior samples that can be used to retroactively
    # capture the start of an epoch if needed.
    prior_samples = []

    # How much historical data to keep (for retroactively capturing epochs)
    buffer_samples = round(buffer_size * fs)

    # Since we may capture very short, rapidly occurring epochs (at, say,
    # 80 per second), I find it best to accumulate as many epochs as possible
    # before calling the next target. This list will maintain the accumulated
    # set.
    epochs = []

    # Create dummy event and auto-set it to generate old behavior (where we
    # call the queue_complete_cb as soon as we have no more epochs to capture).
    # The problem with this old behavior si that if there is a long interval in
    # between stimuli, the next epoch may not be generated until all pending
    # epochs have been captured.
    if source_complete is None:
        source_complete = Event()
        source_complete.set()

    # This is used for communicating events
    if removed_queue is None:
        removed_queue = deque()

    while True:
        # Wait for new data to become available
        data = (yield)
        prior_samples.append((tlb, data))

        # First, check to see what needs to be removed from epoch_coroutines.
        # If it doesn't exist, it may already have been captured.
        skip = []
        n_remove = 0
        n_pop = 0
        while removed_queue:
            info = removed_queue.popleft()

            # This is a unique identifier.
            key = info['t0'], info.get('key', None)
            if key not in epoch_coroutines:
                n_remove += 1
                skip.append(key)
            else:
                epoch_coroutines.pop(key)
                n_pop += 1

        if n_remove or n_pop:
            log.debug('Marked %d epochs for removal, removed %d epochs', n_remove, n_pop)

        # Send the data to each coroutine. If a StopIteration occurs,
        # this means that the epoch has successfully been acquired and has
        # been sent to the callback and we can remove it. Need to operate on
        # a copy of list since it's bad form to modify a list in-place.
        for key, epoch_coroutine in list(epoch_coroutines.items()):
            try:
                epoch_coroutine.send((tlb, data))
            except StopIteration:
                epoch_coroutines.pop(key)

        # Check to see if more epochs have been requested. Information will be
        # provided in seconds, but we need to convert this to number of
        # samples.
        n_queued = 0
        n_invalid = 0
        while queue:
            info = queue.popleft()
            key = info['t0'], info.get('key', None)
            if key in skip:
                skip.remove(key)
                n_invalid += 1
                continue
            n_queued += 1

            # Figure out how many samples to capture for that epoch
            info['prestim_time'] = prestim_time
            info['poststim_time'] = poststim_time
            info['epoch_size'] = epoch_size if epoch_size else info['duration']
            total_epoch_size = info['epoch_size'] + poststim_time + prestim_time
            epoch_samples = round(total_epoch_size * fs)
            t0 = round((info['t0'] - prestim_time) * fs)
            epoch_coroutine = capture_epoch(t0, epoch_samples, info,
                                            epochs.append, fs)

            try:
                # Go through the data we've been caching to facilitate
                # historical acquisition of data. If this completes without a
                # StopIteration, then we have not finished capturing the full
                # epoch.
                for prior_sample in prior_samples:
                    epoch_coroutine.send(prior_sample)
                if key in epoch_coroutines:
                    raise ValueError(f'Duplicate epochs not supported. Got {key}.')
                epoch_coroutines[key] = epoch_coroutine
            except StopIteration:
                pass

        if n_queued or n_invalid:
            log.debug('Queued %d epochs, %d were invalid', n_queued, n_invalid)

        tlb = tlb + data.shape[-1]

        # Once the new segment of data has been processed, pass all complete
        # epochs along to the next target.
        if len(epochs) != 0:
            if isinstance(epochs[0], PipelineData):
                merged = concat(epochs, axis=-3)
            else:
                merged = np.concatenate([e[np.newaxis] for e in epochs], axis=0)
            target(merged)
            epochs[:] = []

        # Check to see if any of the cached samples are older than the
        # specified buffer_samples and discard them.
        while True:
            oldest_samples = prior_samples[0]
            tub = oldest_samples[0] + oldest_samples[1].shape[-1]
            if tub < (tlb - buffer_samples):
                prior_samples.pop(0)
            else:
                break

        if source_complete.is_set() \
                and (len(queue) == 0) \
                and (len(epoch_coroutines) == 0) \
                and (empty_queue_cb is not None):
            # If queue and epoch coroutines are complete, call queue callback
            # once and only once.
            empty_queue_cb()
            empty_queue_cb = None


@coroutine
def accumulate(n, axis, newaxis, status_cb, target):
    """
    Accumulate data segments and concatenate once N segments are received.

    Parameters
    ----------
    n : int
        Number of segments to accumulate.
    axis : int
        Axis to concatenate along.
    newaxis : bool
        If True, add a new axis before concatenation.
    status_cb : callable, optional
        Called with the current count of accumulated segments.
    target : callable
        Recipient of concatenated data.
    """
    data = []
    while True:
        d = (yield)
        if d is Ellipsis:
            data = []
            target(d)
            continue

        if newaxis:
            data.append(d[np.newaxis])
        else:
            data.append(d)
        if len(data) == n:
            data = concat(data, axis=axis)
            target(data)
            data = []

        if status_cb is not None:
            status_cb(len(data))


@coroutine
def downsample(q, target):
    """
    Downsample data by integer factor q (decimation without filtering).

    Parameters
    ----------
    q : int
        Downsampling factor.
    target : callable
        Recipient of downsampled data.
    """
    y_remainder = None

    while True:
        if y_remainder is None:
            y = (yield)
        else:
            y_new = (yield)
            y = concat((y_remainder, y_new), axis=-1)

        remainder = y.shape[-1] % q
        if remainder != 0:
            y_remainder = y[..., -remainder:]
            y = y[..., :-remainder]
        else:
            y_remainder = None

        result = y[..., ::q]
        # Check the sample axis, not len(): for 2D (channel, time) data,
        # len() is the number of channels, so an empty block (e.g., a short
        # read that left fewer than q samples) would otherwise be passed on.
        if result.shape[-1]:
            target(result)


@coroutine
def decimate(q, target):
    """
    Decimate data by factor q (low-pass filtering followed by downsampling).

    Parameters
    ----------
    q : int
        Decimation factor.
    target : callable
        Recipient of decimated data.
    """
    b, a = signal.cheby1(4, 0.05, 0.8 / q)
    if np.any(np.abs(np.roots(a)) > 1):
        raise ValueError('Unstable filter coefficients')

    y = (yield)
    s0 = getattr(y, 's0', 0)

    # Create the initial state for the filter (we call it zf since we will just
    # repeatedly use this on each iteration).
    zf = signal.lfilter_zi(b, a)
    if y.ndim == 2:
        zf = zf[np.newaxis]

    while True:
        remainder = y.shape[-1] % q

        y_filt, zf = signal.lfilter(b, a, y, zi=zf, axis=-1)
        if isinstance(y, PipelineData):
            y_filt = PipelineData(y_filt, y.fs, y.s0, y.channel, y.metadata)

        if remainder != 0:
            y_remainder = y_filt[..., -remainder:]
            y_filt = y_filt[..., :-remainder]
        else:
            y_remainder = None

        result = y_filt[..., ::q]
        if isinstance(result, PipelineData):
            result.s0 = s0
        s0 += result.shape[-1]

        if result.shape[-1] > 0:
            target(result)

        if y_remainder is not None:
            y = concat((y_remainder, (yield)), axis=-1)
        else:
            y = (yield)


@coroutine
def discard(discard_samples, cb):
    """
    Discard a fixed number of samples from the start of the stream.

    Parameters
    ----------
    discard_samples : int
        Number of samples to discard.
    cb : callable
        Target for samples after discarding.
    """
    to_discard = discard_samples
    while True:
        samples = (yield)
        if samples is Ellipsis:
            to_discard = discard_samples
            cb(samples)
            continue

        if to_discard == 0:
            cb(samples)
        elif samples.shape[-1] <= to_discard:
            to_discard -= samples.shape[-1]
        elif samples.shape[-1] > to_discard:
            samples = samples[..., to_discard:]
            to_discard = 0
            cb(samples)


@coroutine
def capture(fs, queue, target):
    """
    Capture segments of data on command.

    Parameters
    ----------
    fs : float
        Sampling rate.
    queue : deque
        Queue of capture commands (t0).
    target : callable
        Recipient of captured segments.
    """
    s0 = 0
    t_start = None  # Time, in seconds, of capture start
    s_next = None  # Sample number for capture

    while True:
        # Wait for new data to come in
        data = (yield)
        try:
            # We've recieved a new command. The command will either be None
            # (i.e., no more acquisition for a bit) or a floating-point value
            # (indicating when next acquisition should begin).
            info = queue.popleft()
            if info is not None:
                t_start = info['t0']
                s_next = round(t_start * fs)
                target(Ellipsis)
            elif info is None:
                s_next = None
            else:
                raise ValueError('Unsupported queue input %r', info)
        except IndexError:
            pass

        if (s_next is not None) and (s_next >= s0):
            i = s_next - s0
            if i < data.shape[-1]:
                d = data[..., i:]
                d.metadata['capture'] = t_start
                target(d)
                s_next += d.shape[-1]

        s0 += data.shape[-1]


@coroutine
def delay(n, target):
    """
    Introduce a delay of n samples by emitting NaNs first.

    Parameters
    ----------
    n : int
        Delay in samples.
    target : callable
        Recipient of delayed data.
    """
    data = np.full(n, np.nan)
    while True:
        target(data)
        data = (yield)


@coroutine
def edges(min_samples, target, initial_state=False, fs='auto', detect='both',
          min_events=0):
    """
    Detect rising and falling edges in a boolean signal.

    Parameters
    ----------
    min_samples : int
        Minimum samples for debouncing.
    target : callable
        Recipient of Events instance.
    initial_state : bool, optional
        Initial state of the signal.
    fs : float or 'auto', optional
        Sampling rate.
    detect : {'both', 'rising', 'falling'}
        Type of edges to detect.
    min_events : int, optional
        Minimum number of events to accumulate before emitting.
    """
    if min_samples < 1:
        raise ValueError('min_samples must be >= 1')

    # Get timestamp of first chunk
    new_samples = (yield).astype('bool')
    prior_samples = np.tile(initial_state, min_samples).astype('bool')

    if isinstance(new_samples, PipelineData):
        prior_samples = PipelineData(prior_samples,
                                     s0=new_samples.s0-min_samples,
                                     fs=new_samples.fs,
                                     channel=new_samples.channel[0],
                                     metadata=new_samples.metadata)
        s0 = prior_samples.s0
        fs = prior_samples.fs
    else:
        s0 = -min_samples
        if fs == 'auto':
            fs = None

    events = []
    events_s0 = s0

    while True:
        if new_samples.ndim == 1:
            pass
        elif (new_samples.ndim == 2) and (new_samples.shape[0] == 1):
            new_samples = new_samples[0]
        else:
            raise ValueError('Cannot handle N-dimensional data')

        n_samples = new_samples.shape[-1]
        samples = concat((prior_samples, new_samples), axis=-1)
        epochs = util.debounce_epochs(util.epochs(samples), min_samples)

        for lb, ub in epochs:
            if detect in ('rising', 'both') and lb > 0:
                events.append(('rising', lb + s0))
            if detect in ('falling', 'both') and ub < samples.shape[-1]:
                events.append(('falling', ub + s0))

        s0 += n_samples

        if len(events) >= min_events:
            target(Events(events, events_s0, s0, fs))
            events = []
            events_s0 = s0

        prior_samples = samples[..., -min_samples:]
        new_samples = (yield).astype('bool')


@coroutine
def average(n, target):
    """
    Running average of incoming segments.

    Parameters
    ----------
    n : int
        Number of segments to average.
    target : callable
    """
    data = (yield)
    axis = 0
    while True:
        while data.shape[axis] >= n:
            s = [Ellipsis] * data.ndim
            s[axis] = np.s_[:n]
            target(data[s].mean(axis=axis))
            s[axis] = np.s_[n:]
            data = data[s]
        new_data = (yield)
        data = np.concatenate((data, new_data), axis=axis)


@coroutine
def auto_scale(scale, baseline, target):
    """
    Automatically scale data based on a baseline period.

    Parameters
    ----------
    scale : float
        Target maximum value.
    baseline : float
        Duration in seconds for baseline calculation.
    target : callable
    """
    data = (yield)
    # Now that we have our first chunk of data, calculate some basics.
    fs = data.fs
    baseline_samples = int(np.round(baseline * fs))

    # Accumulate data until we have spooled enough to do our baseline estimate.
    # All pipeline steps downstream from this one will appear to be
    # unresponsive until this step completes.
    while data.shape[-1] < baseline_samples:
        data = concat((data, (yield)), axis=-1)

    # Now, discard the pre-baseline samples.
    baseline_max = data[..., :baseline_samples].view(np.ndarray).max()
    sf = scale / baseline_max
    log.info('Autoscaling %f to %f using %f', baseline_max, scale, sf)

    # Immediately send the data accumulated for the baseline (plus any extra
    # data that was captured), then wait for the next chunk of data.
    while True:
        data = data * sf
        if isinstance(data, PipelineData):
            data.metadata['baseline_max'] = baseline_max
            data.metadata['sf'] = sf
        target(data)
        data = (yield)


@coroutine
def continuous_auto_scale(scale, target):
    """
    Update scaling factor continuously based on global max seen so far.
    """
    baseline_max = 0
    while True:
        data = (yield)
        baseline_max = max(baseline_max, data.view(np.ndarray).max())
        sf = scale / baseline_max
        if isinstance(data, PipelineData):
            #data.metadata['baseline_max'] = baseline_max
            #data.metadata['sf'] = sf
            pass
        target(data * sf)


@coroutine
def auto_th(n, baseline, target, fs='auto', mode='positive', auto_th_cb=None,
            current_th_cb=None):
    """
    Set threshold based on standard deviation of baseline.

    Parameters
    ----------
    n : float
        Standard deviations for threshold.
    baseline : float
        Duration of baseline in seconds.
    target : callable
        Recipient of boolean thresholded data.
    fs : float or 'auto', optional
    mode : {'positive', 'negative', 'both'}
    auto_th_cb : callable, optional
        Callback for calculated threshold.
    current_th_cb : callable, optional
        Callback to override calculated threshold.
    """
    data = (yield)

    if fs == 'auto':
        fs = data.fs
    baseline_samples = int(np.round(baseline * fs))

    while data.shape[-1] < baseline_samples:
        data = concat((data, (yield)), axis=-1)

    auto_th = data[..., :baseline_samples].view(np.ndarray).std() * n
    log.info('Automatic threshold set to %f', auto_th)
    if auto_th_cb is not None:
        auto_th_cb(auto_th)

    th = (lambda: auto_th) if current_th_cb is None else current_th_cb
    if mode == 'positive':
        th_cb = lambda d, th=th: d >= th()
    elif mode == 'negative':
        th_cb = lambda d, th=th: d <= -th()
    elif mode == 'both':
        th_cb = lambda d, th=th: (d >= th()) | (d <= -th())
    else:
        raise ValueError(f'Unsupported mode: "{mode}"')

    while True:
        if isinstance(data, PipelineData):
            data.metadata['auto_th'] = th
        target(th_cb(data))
        data = (yield)


@coroutine
def derivative(initial_state, target):
    """
    Time derivative of input signal.

    Parameters
    ----------
    initial_state : float
        Initial value for calculation.
    target : callable
    """
    new_samples = (yield)
    initial_shape = list(new_samples.shape)
    initial_shape[-1] = 1
    initial_state = np.full(initial_shape, fill_value=initial_state)
    if isinstance(new_samples, PipelineData):
        initial_state = PipelineData(initial_state,
                                     s0=new_samples.s0-1,
                                     fs=new_samples.fs,
                                     channel=new_samples.channel,
                                     metadata=new_samples.metadata)
    while True:
        samples = concat((initial_state, new_samples), axis=-1)
        target(np.diff(samples) * samples.fs)
        initial_state = samples[..., -1:]
        new_samples = (yield)


@coroutine
def extract_power(frequency, window, target):
    """
    Quadrature demodulation to extract power at a specific frequency.

    Parameters
    ----------
    frequency : float
        Target frequency.
    window : str
        Scipy window name.
    target : callable
    """
    kernel = None
    n = None

    while True:
        d = (yield)
        if kernel is None:
            kernel = 2 * np.exp(-1j * 2 * np.pi * d.t * frequency)
            n = d.n_time
            w = signal.get_window(window, n)
            kernel = kernel * (w / w.mean()) / n
        p = np.abs(np.dot(d, kernel))[np.newaxis]
        result = PipelineData(
            p,
            s0=d.s0 / n,
            fs=d.fs / n,
            metadata=d.metadata, channel=d.channel,
        )
        target(result)


################################################################################
# Events data
################################################################################
@coroutine
def event_rate(block_size, block_step, target, s0_mode='center'):
    """
    Calculate sliding-window event rate.

    Parameters
    ----------
    block_size : int
        Window size in samples.
    block_step : int
        Step size in samples.
    target : callable
    s0_mode : {'center', 'left', 'right'}
    """
    events = (yield)
    s0 = events.start + block_size * 0.5
    fs = events.fs / block_step

    while True:
        events = combine_events((events, (yield)))
        blocks = []
        while events.range_samples > block_size:
            block = events.get_range_samples(
                events.start,
                events.start + block_size
            )
            blocks.append(block)
            events = events.get_range_samples(
                events.start + block_step,
                events.end
            )
        if blocks:
            rate = [b.rate() for b in blocks]

            # In general, psiepxeriment prefers 2D data (even for singleton
            # channels), so upcast.
            data = PipelineData([rate], s0=s0, fs=fs)
            target(data)
            s0 += len(rate)


################################################################################
# Multichannel continuous data
################################################################################
@coroutine
def mc_reference(matrix, target):
    """
    Apply a referencing matrix to multichannel data.

    Parameters
    ----------
    matrix : np.ndarray
        Referencing matrix.
    """
    while True:
        data = matrix @ (yield)
        target(data)


@coroutine
def mc_select(channel, labels, target):
    """
    Select a specific channel from multichannel data.

    Parameters
    ----------
    channel : int or str
        Channel index or label.
    labels : list of str
        List of channel labels.
    """
    if isinstance(channel, int):
        i = channel
    elif labels is not None:
        i = labels.index(channel)
    else:
        raise ValueError(f'Unsupported channel: {channel}')

    while True:
        data = (yield)
        if data.ndim != 2:
            raise ValueError('Input must be channel x time')
        target(data[i])


################################################################################
# Epoch pipelines
################################################################################
@coroutine
def detrend(mode, target):
    """
    Detrend epoched data.

    Parameters
    ----------
    mode : {None, 'constant', 'linear'}
        Detrending mode.
    """
    while True:
        data = (yield)
        if isinstance(data, PipelineData) and data.ndim != 3:
            raise ValueError('Cannot detrend')
        if mode is None:
            target(data)
        else:
            data_detrend = signal.detrend(data, axis=-1, type=mode)
            if isinstance(data, PipelineData):
                data_detrend = PipelineData(data_detrend, data.fs, data.s0,
                                            data.channel, data.metadata)
            target(data_detrend)


@coroutine
def events_to_info(trigger_edge, base_info, target):
    """
    Convert events to epoch info dictionaries.

    Parameters
    ----------
    trigger_edge : str
        Event name that triggers epoching.
    base_info : dict
        Base metadata for the epoch.
    """
    while True:
        events = (yield)
        results = []
        for e, ts in events:
            if e == trigger_edge:
                info = base_info.copy()
                info['t0'] = ts
                results.append(info)
        target(results)


@coroutine
def reject_epochs(reject_threshold, mode, status_cb, valid_target):
    """
    Discard epochs containing artifacts based on threshold.

    Parameters
    ----------
    reject_threshold : float or callable
        Rejection threshold.
    mode : {'absolute value', 'amplitude'}
        Rejection logic.
    status_cb : callable
        Callback with boolean mask of accepted epochs.
    valid_target : callable
        Recipient of accepted epochs.
    """
    if mode == 'absolute value':
        accept = lambda s, th: np.max(np.abs(s), axis=-1) < th
    elif mode == 'amplitude':
        accept = lambda s, th: np.ptp(s, axis=-1) < th

    # This reduces the likelihood of name collisions (i.e., if the calling code
    # provides a lambda that uses a variable name, it's very unlikely to be
    # __th_cb__).
    if not callable(reject_threshold):
        __th_cb__ = lambda: reject_threshold
    else:
        __th_cb__ = reject_threshold

    while True:
        data = (yield)
        if isinstance(data, PipelineData):
            if data.n_channels != 1:
                raise ValueError('Not supported for multichannel data')
            if data.n_epochs is None:
                raise ValueError('Not supported for un-epoched data')
        else:
            if data.ndim != 3:
                raise ValueError('Must have 3 dimensions (epoch, channel, time)')
            elif data.shape[1] != 1:
                raise ValueError('Only one channel supported')

        # Check for valid epochs and send them if there are any
        th = __th_cb__()
        mask = accept(np.asarray(data), th)[:, 0]
        valid_data = data[mask]
        if isinstance(valid_data, PipelineData):
            valid_data.add_metadata('reject_threshold', th)

        if len(valid_data) != 0:
            valid_target(valid_data)
        if status_cb is not None:
            status_cb(mask)
