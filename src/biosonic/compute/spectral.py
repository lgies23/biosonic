import warnings
from typing import Any, Literal, Optional, Tuple, Union, get_args

import numpy as np
from numpy.typing import NDArray
from scipy import fft
from scipy.stats import gmean

from ..handle import AudioSignal
from .utils import (
    cumulative_distribution_function,
    exclude_trailing_and_leading_zeros,
    shannon_entropy
)


def spectrum(
    signal: AudioSignal,
    n_fft: Optional[int] = None,
    *,
    mode: Union[str, int, float] = 'amplitude'
    ) -> Tuple[Optional[NDArray[np.float32]], NDArray[np.float32]]:
    """
    Computes the magnitude spectrum of a signal, allowing for amplitude, power, or arbitrary exponentiation of the magnitude.

    Parameters
    ----------
        signal : AudioSignal
        n_fft : int, optional
            Number of points in the FFT. If not provided, defaults to the length of the signal.
        mode : Union[str, int], default='amplitude'
            Specifies how to compute the spectrum:
            - 'amplitude': return the amplitude spectrum (\\|FFT|).
            - 'power': return the power spectrum (\\|FFT|^2).
            - int or float: raise the magnitude to the given power (e.g., 3 for \\|FFT|^3).

    Returns
    -------
        Tuple[NDArray[np.float32], NDArray[np.float32]]
            A tuple (frequencies, spectrum), where:
            - frequencies: If sr is provided. 1D array of frequency bins corresponding to the spectrum.
            - spectrum: 1D array of the transformed frequency-domain representation (magnitude raised to the specified power).

    Raises
    ------
        ValueError
            If `mode` is a string but not one of the supported options.
        TypeError
            If `mode` is not a string, int, or float.

    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    freqs = None
    if n_fft is None:
        n_fft = len(signal.data)

    if len(signal.data) == 0:
        warnings.warn("Input signal is empty; returning an empty spectrum.", RuntimeWarning)
        return freqs, np.array([], dtype=np.float32)

    if signal.srate is not None:
        freqs = fft.rfftfreq(n_fft, d=1/signal.srate)
    magnitude_spectrum = np.abs(fft.rfft(signal.data, n=n_fft))

    if isinstance(mode, str):
        mode = mode.lower()
        if mode == 'amplitude':
            return freqs, magnitude_spectrum
        elif mode == 'power':
            return freqs, magnitude_spectrum ** 2
        else:
            raise ValueError(f"Invalid string mode '{mode}'. Use 'amplitude', 'power', or an integer.")
    elif isinstance(mode, (int, float)) and not isinstance(mode, bool):
        return freqs, magnitude_spectrum ** mode
    else:
        raise TypeError(f"'mode' must be a string, int or float, not {type(mode).__name__}.")


def quartiles(signal: AudioSignal) -> Tuple[float, float, float]:
    """
    Compute the 1st, 2nd (median), and 3rd quartiles of the power spectrum of a signal.

    Parameters
    ----------
        signal : AudioSignal

    Returns
    -------
        q1 : float
            Frequency at which the cumulative power spectrum reaches the 25% mark.
        q2 : float
            Frequency at which the cumulative power spectrum reaches the 50% mark (median frequency).
        q3 : float
            Frequency at which the cumulative power spectrum reaches the 75% mark.

    Raises
    ------
        ValueError
            If the input signal is empty.
        ValueError
            If the input signal contains only zeros.
        ValueError
            If the spectrum output is inconsistent (e.g., mismatched lengths).

    Notes
    -----
        This function calculates spectral quartiles using the cumulative distribution function (CDF)
        of the signal's power spectrum. Quartiles are determined by finding the frequencies
        at which the CDF crosses 25%, 50%, and 75%.

    See Also
    --------
        spectrum : Computes the spectral envelope of a signal.
        cumulative_distribution_function : Computes the normalized cumulative sum of a spectrum.
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    if len(signal.data) == 0:
        raise ValueError("Input is empty")

    frequencies, envelope = spectrum(signal, mode="power")
    cdf = cumulative_distribution_function(envelope)

    if frequencies is None or len(frequencies) != len(envelope):
        raise ValueError("Frequency bins don't match envelope")
    if np.all(signal.data == 0):
        raise ValueError("Signal contains no nonzero values")

    return frequencies[np.searchsorted(cdf, 0.25)], frequencies[np.searchsorted(cdf, 0.5)], frequencies[np.searchsorted(cdf, 0.75)]

def bandwidth(
    signal: AudioSignal,
    threshold: int = -10,
    ) -> float:
    """
    Compute the bandwidth of a signal based on its power spectrum.
    Uses a dB threshold.

    Parameters
    ----------
        signal : AudioSignal
            Input signal.
        threshold : int, optional
            Threshold in dB below the peak power to define the bandwidth. Default is -10 dB.

    Returns
    -------
        int
            Bandwidth of the signal in Hz.         
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    if len(signal.data) == 0:
        raise ValueError("Input signal is empty; cannot compute bandwidth.")

    freqs, ps = spectrum(signal, mode="power")
    bw = freqs[ps >= np.max(ps) * 10**(threshold / 10)]
    if len(bw) == 0:
        raise ValueError("No frequencies found above the specified threshold; cannot compute bandwidth.")
    return bw[-1] - bw[0]


def flatness(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    """
    Compute the spectral flatness (also known as Wiener entropy) of a signal.

    Spectral flatness is a measure of how noise-like a signal is. A flatness close to 1
    indicates a flat (white noise-like) spectrum, whereas a value close to 0 indicates
    a peaky (tonal) spectrum.

    Parameters
    ----------
        signal : AudioSignal
            Time-domain input signal (1D array-like).

    Returns
    -------
        float
            Spectral flatness value, defined as the ratio of the geometric mean to the arithmetic mean
            of the signal's power spectrum (excluding leading/trailing zeros).

    Raises
    ------
        ValueError
            If input signal is empty, contains only zeros, or the computed flatness is not a float (from np.mean and scipy's gmean).

    References
    ----------
        Sueur, J. (2018). Sound Analysis and Synthesis with R*. Springer International Publishing, p. 299.
        https://doi.org/10.1007/978-3-319-77647-7
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."

    if len(signal.data) == 0:
        raise ValueError("Input signal is empty")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, envelope = spectrum(signal, mode="power")
    ps_wo_zeros = exclude_trailing_and_leading_zeros(envelope)
    if len(ps_wo_zeros) == 0:
        raise ValueError("Input signal contained only zero values")

    flatness_ = gmean(ps_wo_zeros) / np.mean(ps_wo_zeros)
    if not np.isscalar(flatness_) or not isinstance(flatness_, (float, np.floating)):
        raise ValueError(f"Received wrong data type for spectral flatness: {type(flatness_)}")
    # TODO transform to dB
    return flatness_


def spectral_moments(
        signal: AudioSignal
        ) -> Tuple[
            Union[float, np.floating[Any]],
            Union[float, np.floating[Any]],
            Union[float, np.floating[Any]],
            Union[float, np.floating[Any]]
            ]:
    """
    Calculate the first four spectral moments (centroid, variance, skewness, kurtosis) of a signal.

    Parameters
    ----------
    signal : AudioSignal
        Input signal.

    Returns
    -------
        float or np.floating
            Spectral centroid in Hz
        float or np.floating
            Spectral variance in Hz^2
        float or np.floating
            Spectral skewness
        float or np.floating
            Spectral kurtosis


    References
    ----------
        Klapuri A, Davy M. 2006 Signal processing methods for music transcription.
        New York: Springer. p.136
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    freqs, ms = spectrum(signal, mode="power")
    assert isinstance(freqs, np.ndarray) and isinstance(ms, np.ndarray), "Spectrum output is not a NumPy array"
    assert freqs.all() is not None, "Frequency bins are None"
    # normalize spectrum
    ms = ms / np.sum(ms)
    centroid_ = np.average(freqs, weights=ms)
    variance_ = np.sum((freqs-centroid_)**2 * ms)
    if variance_ == 0:
        warnings.warn("Variance of signal is 0, returning NaN for skewness and kurtosis", RuntimeWarning)
        return centroid_, variance_, np.nan, np.nan
    skewness_ = (np.sum(ms * (freqs-centroid_)**3))/(variance_**3)
    kurtosis_ = (np.sum(ms * (freqs-centroid_)**4))/(variance_**4)

    return centroid_, variance_, skewness_, kurtosis_


def centroid(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    r"""
    Compute the spectral centroid of a signal.

    The spectral centroid represents the "center of mass" of the power spectrum,
    giving a measure of where the energy of the spectrum is concentrated. It is
    calculated as the first spectral moment, or the weighted average of the frequency components, using the
    magnitude spectrum as weights:

        .. math::
            C_f=\sum_{k \epsilon K_+}k X(k)

    Parameters
    ----------
        data : ArrayLike
            Input time-domain signal. Must be one-dimensional and convertible to a NumPy array.

        sr : int
            Sampling rate of the input signal in Hz.

    Returns
    -------
        float or np.floating
            Spectral centroid in Hz. A higher value indicates that the signal's energy
            is biased toward higher frequencies.

    Raises
    ------
        ValueError
            If the computed centroid is not a scalar floating-point value.

    Examples
    --------
        >>> np.random.seed(42)
        >>> signal = AudioSignal(data=np.random.randn(1024), srate=44100)
        >>> centroid(signal)
        np.float64(11027.612111105851)

    References
    ----------
        Klapuri A, Davy M. 2006 Signal processing methods for music transcription.
        New York: Springer. p.136
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    centroid_, _, _, _ = spectral_moments(signal)

    return centroid_


def variance(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    r"""
    Compute the mean spectral variance (second spectral moment) of a signal.
    It is calculated as

        .. math::
            S_f=S_f=\sqrt{\sum_{k \epsilon K_+}(k-C_f)^2 X(k)}

    Parameters
    ----------
        signal : AudioSignal
            Input signal.

    Returns
    -------
        float or np.floating
            The variance of the signal.

    Examples
    --------
        >>> import numpy as np
        >>> signal = AudioSignal(data=np.array([1.0, 2.0, 3.0, 4.0, 5.0]), srate=1)
        >>> variance(signal)
        np.float64(0.006665046584300225)

    References
    ----------
        Klapuri A, Davy M. 2006 Signal processing methods for music transcription.
        New York: Springer. p.136
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    _, variance_, _, _ = spectral_moments(signal)

    return variance_


def skewness(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    r"""
    Compute the spectral skewness (third spectral moment) of a signal.
    The skewness describes the asymmetry of the spectrum
    around the spectral centroid and is calculated as

        .. math::
            \gamma_1=\frac{\sum_{k \epsilon K_+}(k-C_f)^3 X(k)}{S_f^3}

    Parameters
    ----------
    signal : AudioSignal
        Input signal.

    Returns
    -------
        float or np.floating
            The skewness of the signal.

    References
    ----------
        Klapuri A, Davy M. 2006 Signal processing methods for music transcription.
        New York: Springer. p.136

    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    _, _, skew, _ = spectral_moments(signal)
    return skew


def kurtosis(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    r"""
    Compute the spectral kurtosis (fourth spectral moment) of a signal.
    The kurtosis describes the 'peakedness' of the spectrum
    and is calculated as

        .. math::
            \gamma_2=\frac{\sum_{k \epsilon K_+}(k-C_f)^4 X(k)}{S_f^4}

    Parameters
    ----------
    signal : AudioSignal
        Input signal.

    Returns
    -------
        float or np.floating
            The kurtosis of the signal.

    References
    ----------
        Klapuri A, Davy M. 2006 Signal processing methods for music transcription.
        New York: Springer. p.136
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."
    _, _, _, kurt = spectral_moments(signal)
    return kurt


def peak_frequency(signal: AudioSignal) -> Union[float, np.floating[Any]]:
    """
    Computes the peak frequency of a signal using the Fourier transform.

    The function applies the Fast Fourier Transform (FFT) to the input signal to obtain its frequency spectrum.
    It identifies the frequency corresponding to the maximum magnitude in the spectrum, which represents the dominant
    or peak frequency of the signal.

    Parameters
    ----------
        signal : AudioSignal

    Returns
    -------
        float
            The peak frequency in Hz.

    Example
    -------
        >>> import numpy as np
        >>> sampling_rate = 1000.0  # 1000 Hz
        >>> t = np.linspace(0, 1.0, int(sampling_rate), endpoint=False)
        >>> signal = AudioSignal(data=np.sin(2 * np.pi * 50 * t), srate=sampling_rate)
        >>> freq = peak_frequency(signal)
        >>> print(freq)
        50.0

    Notes
    -----
        - The function assumes the input signal is real-valued and uniformly sampled.
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    if len(signal.data) == 0:
        raise ValueError("Input signal is empty; could not determine peak frequency.")

    freqs, ps = spectrum(signal, mode="power")
    assert freqs is not None
    return float(freqs[np.argmax(ps)])


def power_spectral_entropy(
        signal: AudioSignal,
        n_fft: Optional[int] = None,
        hop_overlap: int = 50,
        unit: Literal["bits", "nat", "dits", "bans", "hartleys"] = "bits",
        *args: Any,
        **kwargs: Any
        ) -> Tuple[float, float]:
    """
    Calculates the power spectral entropy as follows:
    1. Compute power spectrum
    2. Normalize to have a PMF (probability mass function)
    3. Calculate Shannon-Wiener entropy of PMF

    Args:
        signal : AudioSignal
        n_fft : int, optional
            Number of points in the FFT. If not provided, defaults to the length of the signal.
        unit : str, optional
            Desired unit of the entropy, determines the logarithmic base used for calculatein.
            Choose from "bits" (log2), "nat" (ln), or "dits"/"bans"/"hartleys" (log10).
            Defaults to "bits".

    Returns:
        float
            Power spectral entropy.
    References:
        1. https://de.mathworks.com/help/signal/ref/spectralentropy.html accessed January 13th, 2025. 18:34 pm
        2. https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.stats.entropy.html accessed May 20th 2025, 11:32 am
        3. Shannon C. E. 1948 A mathematical theory of communication. The Bell System Technical Journal XXVII.

    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    assert isinstance(hop_overlap, int) and 0 <= hop_overlap < 100, "'hop_overlap' must be an integer between 0 and 100."
    if n_fft is None:
        n_fft = len(signal.data)
    # _, psd = signal.welch(signal.data, signal.srate, nperseg=n_fft, noverlap=n_fft//hop_overlap)
    # # returns psd - frequency spectrum squared and scaled by sum - unit is Pa^2/Hz
    _, psd = spectrum(signal, n_fft=n_fft, mode="power")
    psd = exclude_trailing_and_leading_zeros(psd)
    psd_sum: np.float32 = np.sum(psd)
    psd_norm = psd / psd_sum
    # Ensure no zero values in normalized power distribution because H is undefined with p=0
    psd_norm = psd_norm[psd_norm > 0]
    return shannon_entropy(psd_norm, unit, *args, **kwargs)


AmplitudeMeaurements = Literal["rms", "peak", "p2p"]

def signal_to_noise_ratio(
        signal: AudioSignal,
        noise: Optional[AudioSignal] = None,
        time_bounds: Optional[Tuple[float, float]] = None,
        amplitude_measurement: Optional[AmplitudeMeaurements] = "rms"
    ) -> float:
    """
    Computes the signal-to-noise ratio of a signal using a given noise segment or the 
    time bounds of noise inside the given signal.

    Parameters
    ----------
        signal : AudioSignal
        noise: Optional[AudioSignal]
            If provided, the noise segment will be used to compute the SNR.
        time_bounds: Optional[Tuple[float, float]]
            If provided, the time bounds (in seconds) of the noise segment within the signal will 
            be used to compute the SNR. The tuple should contain (start_time, end_time) in seconds.
        amplitude_measurement: Optional[AmplitudeMeaurements]
            Specifies how to measure the amplitude for SNR calculation.
            Either "rms" (root mean square), "peak" (maximum absolute value), or "p2p" (peak-to-peak).
            If not provided, defaults to "rms".

    Returns
    -------
        float
            Signal-to-noise ratio in decibels (dB).

    Notes
    -----
        The SNR is calculated as 20 * log10(A_signal / A_noise), 
        where A_signal is the amplitude of the signal and A_noise is the amplitude of the noise.
        A higher SNR indicates a cleaner signal with less noise.

    References
    ----------

    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    if len(signal.data) == 0:
        raise ValueError("Input signal is empty; cannot compute SNR.")

    if amplitude_measurement not in get_args(signal_to_noise_ratio.__annotations__['amplitude_measurement']):
        raise ValueError(f"Invalid amplitude_measurement '{amplitude_measurement}'. Must be one of {get_args(AmplitudeMeaurements)}.")

    if noise is None and time_bounds is None:
        raise ValueError("Either 'noise' or 'time_bounds' must be provided to compute SNR.")
    
    if noise is not None:
        assert isinstance(noise, AudioSignal), "'noise' must be of type AudioSignal."
        if len(noise.data) == 0:
            raise ValueError("Input noise signal is empty; cannot compute SNR.")

    elif time_bounds is not None:
        noise = signal.data[int(time_bounds[0]*signal.srate):int(time_bounds[1]*signal.srate)]

    if amplitude_measurement == "rms":
        amp_signal = np.sqrt(np.mean(signal.data**2))
        amp_noise = np.sqrt(np.mean(noise.data**2))
    elif amplitude_measurement == "peak":
        amp_signal = np.max(np.abs(signal.data))
        amp_noise = np.max(np.abs(noise.data))
    elif amplitude_measurement == "p2p":
        amp_signal = np.ptp(signal.data)
        amp_noise = np.ptp(noise.data)

    if amp_noise == 0:
        raise ValueError("Estimated noise amplitude is zero; cannot compute SNR.")

    snr = 20 * np.log10(amp_signal / amp_noise)
    return snr


def spectral_features(signal: AudioSignal, bw_kwargs, pse_kwargs) -> dict[str, float | np.floating[Any]]:
    """
    Extracts a set of spectral features from a signal.

    Args:
        signal : AudioSignal
        bw_kwargs : dict
            Additional keyword arguments to be passed to the `bandwidth` function.
        pse_kwargs : dict
            Additional keyword arguments to be passed to the `power_spectral_entropy` function.

    Returns:
        dict
        {"mean_frequency" : float,
        "fq_q1": float,
        "fq_median": float,
        "fq_q3": float,
        "spectral_flatness": float,
        "spectral_centroid": float,
        "spectral_skew": float,
        "spectral_kurtosis": float,
        "spectral_variance": float,
        "peak_frequency": float,
        "pse": float
        }
    """
    assert isinstance(signal, AudioSignal), "'signal' must be of type AudioSignal."
    fq_q1_bin, fq_median_bin, fq_q3_bin = quartiles(signal)
    # freqs, ps = spectrum(signal, mode="power")

    features = {
        # "mean_frequency" : np.average(freqs, weights=ps),  # because centroid is based on magnitude spectrum
        "fq_q1": fq_q1_bin,
        "fq_median": fq_median_bin,
        "fq_q3": fq_q3_bin,
        "bandwidth": bandwidth(signal, **bw_kwargs),
        "spectral_flatness": flatness(signal),
        "spectral_centroid": centroid(signal),
        "spectral_variance": variance(signal),
        "spectral_skew": skewness(signal),
        "spectral_kurtosis": kurtosis(signal),
        "peak_frequency": peak_frequency(signal),
        "pse": power_spectral_entropy(signal, **pse_kwargs)[0]
    }

    return features
