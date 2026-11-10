from typing import Any, Dict, List, Literal, Optional, Tuple, Union, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal as sp_signal
from scipy.fft import fft, ifft, rfft
from scipy.fftpack import dct
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from ..filter import linear_filterbank, log_filterbank, mel_filterbank
from ..handle import AudioSignal
from .spectral import power_spectral_entropy
from .temporal import temporal_entropy
from .utils import window_signal

AmplitudeRef = Literal["max", "1 uPa", "20 uPa"]


def spectrogram(
    signal: AudioSignal,
    *,
    n_fft: Optional[int] = None,
    window_length: int = 512,
    window: Union[str, ArrayLike] = "hann",
    overlap: float = 50,
    noisereduction: Optional[bool] = False,
    complex_output: bool = False,
    db_scale: bool = False,
    clipping_level: Optional[float] = None,
    ref: Optional[AmplitudeRef] = "max"
) -> Tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """
    Compute the spectrogram of a waveform. Uses scipy.signal.stft and is oriented on seewave.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    n_fft : int, optional
        Length of the FFT used, if None, defaults to `window_length`.
    window_length : int, optional
        Length of the window in samples. Must be even. Default is 512.
    window : str or tuple, optional
        Type of window to use (e.g., 'hann', 'hamming' of scipy.signal.windows) or a custom window array.
        Defaults to 'hann'.
    overlap : float, optional
        Overlap between adjacent windows as a percentage (0–100). Default is 50.
    noisereduction : bool, optional
        Apply noise reduction:
        if True, subtract median from spectrogram values. Default is False.
    complex_output : bool, optional
        If True, return the complex STFT result. Will ignore `db_scale` if set to True. Default is False.
    db_scale : bool, optional
        If True, convert to dB scale. Uses `clipping_level` and `ref` for conversion if set. Default is False.
    clipping_level : float, optional
        Clipping level of your recording system for dB/Pa conversion (in dB re 1V/`ref`). Uses `ref` for conversion to dB if db_scale is True.
        Otherwise, values will be converted to Pascal. Default is None.
    ref: str, optional
        Reference for dB/Pa conversion. Either "max", "1 uPa", or "20 uPa". If not "max", clipping_level must be set. Default is "max".
    
    Returns
    -------
    Sx : np.ndarray
        Spectrogram array (complex or magnitude depending on `complex_output`).
    t : np.ndarray
        Time vector corresponding to the columns of `Sx`, in seconds.
    f : np.ndarray
        Frequency vector corresponding to the rows of `Sx`, in Hz.

    Raises
    ------
    ValueError
        If `window_length` is not an even number.

    References
    ----------
    [1] Pauli Virtanen, Ralf Gommers, Travis E. Oliphant, Matt Haberland, Tyler Reddy, David Cournapeau,
    Evgeni Burovski, Pearu Peterson, Warren Weckesser, Jonathan Bright, Stéfan J. van der Walt,
    Matthew Brett, Joshua Wilson, K. Jarrod Millman, Nikolay Mayorov, Andrew R. J. Nelson, Eric Jones,
    Robert Kern, Eric Larson, CJ Carey, İlhan Polat, Yu Feng, Eric W. Moore, Jake VanderPlas, Denis
    Laxalde, Josef Perktold, Robert Cimrman, Ian Henriksen, E.A. Quintero, Charles R Harris, Anne M.
    Archibald, Antônio H. Ribeiro, Fabian Pedregosa, Paul van Mulbregt, and SciPy 1.0 Contributors.
    (2020) SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods, 17(3),
    261-272. DOI: 10.1038/s41592-019-0686-2.

    [2] J. Sueur, T. Aubin, C. Simonis (2008). “Seewave: a free modular tool for sound analysis and
    synthesis.” Bioacoustics, 18, 213-226.
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."

    if window_length % 2 != 0:
        raise ValueError("'window_length' must be even")

    noverlap = int(window_length * overlap / 100)

    if isinstance(window, str):
        try:
            window = sp_signal.windows.get_window(window, window_length)
        except ValueError as e:
            raise ValueError(f"Invalid window type: {window}") from e
    else:
        window = np.asarray(window)
        if not isinstance(window, np.ndarray):
            raise TypeError("'window' must be either a string or a 1D NumPy array.")

    f, t, Sx = sp_signal.stft(
        signal.data,
        fs=signal.srate,
        window=window,
        nperseg=window_length,
        noverlap=noverlap,
        n_fft=n_fft if n_fft is not None else window_length,
        padded=False,
        boundary=None
    )

    if complex_output:
        return Sx, t, f

    S_real = np.abs(Sx)

    if db_scale:
        # transform to dB
        if clipping_level is None and ref != "max":
            raise ValueError("If 'db_scale' is True and 'ref' is not 'max', 'clipping_level' must be provided for dB conversion.")
        if ref not in get_args(AmplitudeRef):
            raise ValueError(f"Invalid 'ref' value {ref}. Must be one of: {get_args(AmplitudeRef)}.")

        if ref == "max":
            S_real = 20 * np.log10(S_real / np.max(S_real))
        elif ref in ["1 uPa", "20 uPa"]:
            S_real = clipping_level - 20 * np.log10(S_real)

    elif clipping_level is not None:
        if ref == "max":
            raise ValueError("If 'clipping_level' is provided for Pascal conversion, 'ref' must be either '1 uPa' or '20 uPa'.")
        # transform to Pascals
        clipping_level_pa = 10 ** (clipping_level / 20) * (1e-6 if ref == "1 uPa" else 20e-6)
        S_real = S_real * clipping_level_pa

    # Noise reduction
    if noisereduction is True:
        S_real = S_real - np.median(S_real, axis=0)

    return S_real, t, f


def cepstrum(
        signal: AudioSignal,
        mode: Literal["amplitude", "power"] = "amplitude",
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the cepstrum of a real-valued time-domain signal.

    The cepstrum is computed by taking the inverse Fourier transform
    of the logarithm of the magnitude spectrum. Depending on the `mode`,
    this function returns either the amplitude or power cepstrum.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    mode : {"amplitude", "power"}, optional
        Type of cepstrum to compute:
        - "amplitude" : Returns the absolute value of the inverse FFT of the log-magnitude spectrum.
        - "power"     : Returns the squared magnitude of the inverse FFT of the log-power spectrum.
        Default is "amplitude".

    Returns
    -------
    cepstrum : ArrayLike
        The computed cepstrum (amplitude or power based on the selected mode).
    quefrencies : ArrayLike
        Array of quefrency values (in seconds), corresponding to each element in the cepstrum.

    References
    ----------
    Childers DG, Skinner DP, Kemerait RC. 1977
    The cepstrum: A guide to processing. Proc. IEEE 65, 1428–1443.
    (doi:10.1109/PROC.1977.10747)
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."

    if np.all(signal.data == signal.data[0]):
        raise ValueError("Cannot compute cepstrum of flat signal.")

    quefrencies = np.asarray(range(len(signal.data)), dtype=np.float64) / signal.srate

    if mode == "power":
        return np.asarray(np.abs(ifft(np.log(np.abs(fft(signal.data))**2)))**2, dtype=np.float64), quefrencies

    elif mode == "amplitude":
        return np.asarray(np.abs(ifft(np.log(np.abs(fft(signal.data))))), dtype=np.float64), quefrencies

    else:
        raise ValueError(f"Invalid mode for cepstrum calculation: {mode}")


def cepstral_coefficients(
    signal: AudioSignal,
    window_length: int = 512,
    n_filters: int = 32,
    n_ceps: int = 16,
    pre_emphasis: float = 0.97,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    filterbank_type: Literal["mel", "linear", "log"] = "mel",
    skip_first: bool = True,
    timestep: float = 0.01,
    **kwargs: Any
) -> NDArray[np.float32]:
    """
    Compute cepstral coefficients from a signal using the specified filter bank.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    window_length : int
        FFT size in samples.
    n_filters : int
        Number of filters in the filter bank.
    n_ceps : int
        Number of cepstral coefficients to return.
    pre_emphasis : float
        Pre-emphasis coefficient to apply. Default is 0.97
    fmin : float
        Minimum frequency for the filter bank.
    fmax : Optional[float]
        Maximum frequency for the filter bank. Defaults to Nyquist (sr/2).
    filterbank_type : {'mel', 'linear', 'log'}
        Type of filter bank to apply before DCT.
    skip_first : bool
        Wether to excluse the first cepstral coefficient. Defaults to True.
    timestep: float
        Step size for window function.
    **kwargs : dict
        Optional keyword arguments for the filter banks, e.g. corner frequency for mel.

    Returns
    -------
    np.ndarray
        Cepstral coefficient array of shape (n_ceps,).
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."

    def liftering(cc: ArrayLike, D: int = 22) -> NDArray[np.float32]:
        """
        Apply sinusoidal liftering to cepstral coefficients.

        Parameters:
        - cc: Cepstral coefficients (2D array: frames x coefficients)
        - D: Liftering parameter (default 22)

        Returns:
        - Lifted cepstral coefficients
        """
        cc = np.asarray(cc, dtype=np.float32)
        cc_lift = np.zeros(cc.shape)

        n = np.arange(1, cc_lift.shape[1] + 1)
        D = 22
        w = 1 + (D / 2) * np.sin(np.pi * n / D)

        return np.asarray(cc * w, dtype=np.float32)

    # pre-emphasis - from https://www.geeksforgeeks.org/nlp/mel-frequency-cepstral-coefficients-mfcc-for-speech-recognition/
    data_preemphasized = np.append(signal.data[0], signal.data[1:] - pre_emphasis * signal.data[:-1])

    # window and fft
    data_windowed = window_signal(AudioSignal(data_preemphasized, signal.srate), window_length, timestep=timestep)
    mag_frames = np.abs(rfft(data_windowed, window_length))
    pow_frames = (1/window_length) * mag_frames ** 2

    # filter bank selection
    if fmax is None:
        fmax = signal.srate / 2
    if filterbank_type == "mel":
        fbanks, _ = mel_filterbank(n_filters, window_length, signal.srate, fmin, fmax, **kwargs)
    elif filterbank_type == "linear":
        fbanks, _ = linear_filterbank(n_filters, window_length, signal.srate, fmin, fmax)
    elif filterbank_type == "log":
        # raise NotImplementedError("Log frequency scale is not yet implemented for cepstral coefficients in Version 0.")
        fmin_corrected = np.finfo(float).eps if fmin == 0 else fmin
        fbanks, _ = log_filterbank(n_filters, window_length, signal.srate, fmin_corrected, fmax, **kwargs)
    else:
        raise ValueError(f"Unknown filterbank_type: {filterbank_type}")

    audio_filtered = np.dot(pow_frames, fbanks.T)
    audio_filtered = np.where(audio_filtered == 0, np.finfo(float).eps, audio_filtered)  # avoid 0 division
    audio_filtered = 20 * np.log10(audio_filtered)  # to dB

    # DCT to cepstral domain
    ceps = dct(audio_filtered, type=2, norm="ortho", axis=1)

    if skip_first:
        ceps = liftering(ceps)[:, 1:n_ceps+1]  # skip C0
    else:
        ceps = liftering(ceps)[:, :n_ceps]

    return np.asarray(ceps.T, dtype=np.float32)


def spectrotemporal_entropy(
        signal: AudioSignal,
        *args: Any,
        **kwargs: Any
    ) -> float:
    """
    Compute the product of temporal_entropy and power spectral entropy of the input data.

    This function computes two information-theoretic measures — temporal temporal_entropy and
    power spectral entropy — using the same unit and multiplies their values
    to produce a combined spectrotemporal complexity measure.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    unit : {"bits", "nat", "dits", "bans", "hartleys"}, optional
        The logarithmic base to use for temporal_entropy calculations.
        Default is "bits".
    *args : Any
        Additional positional arguments passed to `temporal_entropy` and `power_spectral_entropy`.
    **kwargs : Any
        Additional keyword arguments passed to `temporal_entropy` and `power_spectral_entropy`.

    Returns
    -------
    float
        The temporal_entropy of the input data.

    See Also
    --------
    temporal_entropy : Computes the temporal entropy of the data.
    power_spectral_entropy : Computes the spectral entropy of the data.
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."
    H_t, _ = temporal_entropy(signal, *args, **kwargs)
    H_f, _ = power_spectral_entropy(signal, *args, **kwargs)
    return H_t * H_f


def dominant_frequencies(
        signal: AudioSignal,
        *args: Any,
        n_freqs: int = 1,
        min_height: float = 0.05,
        threshold: float = 0.05,
        min_distance: float = 0.05,
        min_prominence: float = 0.05,
        noise_threshold: float = 0.1,
        **kwargs: Any
    ) -> NDArray[np.float64]:
    """
    Extracts the dominant frequency or frequencies from each time frame of a spectrogram
    based on the scipy.signal function find_peaks.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    n_freqs : Optional[int], default=3
        Number of dominant frequencies to extract per time frame.
        If 1, a 1D array is returned. If >1, a 2D array of shape (time_frames, n_freqs) is returned.
    min_height : Optional[float], default=0.05
        Minimum normalized height of a peak (as a fraction of the spectral magnitude range).
        Must be between 0 and 1.
    min_distance : Optional[float], default=0.05
        Minimum normalized distance between peaks (as a fraction of the total number of frequency bins).
        Must be between 0 and 1.
    min_prominence : Optional[float], default=0.05
        Minimum normalized prominence of a peak (as a fraction of the spectral magnitude range).
        Must be between 0 and 1.
    noise_threshold : Optional[float], default=0.1
        Threshold for a frequency bin to be treated as silent in percent of the median spectrum.
        Must be between 0 and 1.
    *args, **kwargs :
        Additional arguments passed to the scipy.signal ShortTimeFFT class.

    Returns
    -------
    NDArray[np.float32]
        - If n_freqs == 1:
            1D array of shape (time_frames,) containing the dominant frequency per frame.
        - If n_freqs > 1:
            2D array of shape (time_frames, n_freqs) containing the top `n_freqs` dominant
            frequencies per frame. NaNs are used to pad frames with fewer than `n_freqs` detected peaks.
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."

    if not (0.0 <= min_height <= 1.0):
        raise ValueError("min_height must be between 0 and 1")

    if not (0.0 <= min_distance <= 1.0):
        raise ValueError("min_distance must be between 0 and 1")

    if not (0.0 <= min_prominence <= 1.0):
        raise ValueError("min_prominence must be between 0 and 1")

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0 and 1")

    if not (0.0 <= noise_threshold <= 1.0):
        raise ValueError("noise_threshold must be between 0 and 1")

    spec, times, freqs = spectrogram(signal, *args, **kwargs)
    spec_real = np.abs(spec)

    if n_freqs == 1:
        dominant_freqs = np.full(len(times), np.nan)
    else:
        dominant_freqs = np.full((len(times), n_freqs), np.nan)

    median_range: float = float(np.median([np.max(spec_real[:, t]) - np.min(spec_real[:, t]) for t in range(len(times))]))
    noise_threshold = median_range * noise_threshold

    for t in range(len(times)):
        spectrum = spec_real[:, t]
        magnitude_range = float(np.max(spectrum)) - np.min(spectrum)
        if magnitude_range <= noise_threshold:
            continue

        default_peak_params = {
            "height": magnitude_range*min_height,
            "threshold": magnitude_range*threshold,
            "distance": max(1, len(freqs)//(1/min_distance)),
            "prominence": magnitude_range*min_prominence
        }

        peaks, _ = sp_signal.find_peaks(spectrum, **default_peak_params)

        if len(peaks) > 0:
            sorted_peaks = peaks[np.argsort(spectrum[peaks])[::-1]]
            top_peaks = sorted_peaks[:n_freqs]
            top_freqs = freqs[top_peaks]

            if n_freqs == 1:
                dominant_freqs[t] = top_freqs[0]
            else:
                dominant_freqs[t, :len(top_freqs)] = top_freqs

    return dominant_freqs


# def zero_crossings(data: ArrayLike) -> NDArray[np.int64]:
#     # TODO
#     """
#     Calculate the indices of zero crossings in a 1D signal.

#     Parameters
#     ----------
#     data : ArrayLike
#         Input 1D audio signal.

#     Returns
#     -------
#     NDArray[np.int64]
#         Indices where zero crossings occur.
#     """
#     pass


# def zero_crossing_rate(
#         data: ArrayLike,
#         frame_length: int = 2048,
#         hop_length: int = 512
#         ) -> np.float32:
#     # TODO
#     """
#     Calculate the zero crossing rate of a 1D signal.

#     Parameters
#     ----------
#     data : ArrayLike
#         Input 1D audio signal.
#     frame_length : int, optional
#         Length of each frame in samples. Default is 2048.
#     hop_length : int, optional
#         Number of samples to advance between frames. Default is 512.

#     Returns
#     -------
#     np.float32
#         Zero crossing rate of the signal.
#     """
#     pass


# --------- Tokuda ----------
# https://www.ritsumei.ac.jp/~isao/NLM/



# TODO Modulation spectra


def calculate_dominant_frequency_features(
        signal: AudioSignal,
        **kwargs: Any
    ) -> Dict[str, Union[float, NDArray[np.float64]]]:
    """
    Calculate dominant frequency features.

    Returns a dictionary containing the mean, minimum, maximum, range, and modulation of the dominant frequencies
    extracted from the input signal.

    Parameters
    ----------
    signal : AudioSignal
        Input signal object containing data and sampling rate.
    **kwargs : dict
        Additional keyword arguments passed to the `dominant_frequencies` function.

    Returns
    -------
    dict
        A dictionary containing the following keys:
        - "mean_dom": Mean of the detected dominant frequencies.
        - "min_dom": Minimum of the detected dominant frequencies.
        - "max_dom": Maximum of the detected dominant frequencies.
        - "range_dom": Range (max - min) of the detected dominant frequencies.
        - "mod_dom": Modulation of the detected dominant frequencies, calculated as the sum of
        absolute differences between consecutive frequencies divided by the range.

    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."
    dominant_freqs = dominant_frequencies(signal, n_freqs=1, **kwargs)

    # exclude 0 values (no peak detected) from calculations
    dom_freqs_detected = dominant_freqs[dominant_freqs > 0]
    min_dom: float
    max_dom: float
    min_dom, max_dom = float(np.min(dom_freqs_detected)), float(np.max(dom_freqs_detected))
    range_dom = max_dom - min_dom
    cumulative_diff: float = np.sum(np.abs(np.diff(dom_freqs_detected)))
    mod_dom = cumulative_diff / range_dom if range_dom > 0 else 0

    return {
        "mean_dom": np.mean(dom_freqs_detected),
        "min_dom": min_dom,
        "max_dom": max_dom,
        "range_dom": range_dom,
        "mod_dom": mod_dom
    }


def spectrotemporal_features(
        signal: AudioSignal,
        n_dominant_freqs: int = 1,
        **kwargs: Any
    ) -> dict[str, Union[float, np.floating, NDArray[np.float64]]]:
    """
    Extracts a set of spectrotemporal features from a signal.

    Args:
        signal : AudioSignal
            The input signal as an AudioSignal object.
        n_dominant_frequencies : int
            Number of dominant frequencies to extract. Default is 1.
        **kwargs : dict[str, Any]
            Optional parameters for dominant frequency estimation.

    Retuns:
        dict
        {"spectrotemporal_entropy": float,
        "dominant_frequencies": ArrayLike}
    """
    assert type(signal) is AudioSignal, "'signal' must be an instance of AudioSignal."
    features: dict[str, Union[float, NDArray[np.float64]]] = {
        "spectrotemporal_entropy": spectrotemporal_entropy(signal),
        "dominant_freqs": dominant_frequencies(signal, n_freqs=n_dominant_freqs, **kwargs),
    }

    dom_freq_feats = calculate_dominant_frequency_features(signal, **kwargs)
    return {**features, **dom_freq_feats}
