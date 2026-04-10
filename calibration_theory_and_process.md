# Fret Buzz Detection: Theoretical Framework and Threshold Calibration

## 1. Theoretical Background

The vibration of a plucked acoustic guitar string relies on a complex interplay between tensile forces, material stiffness, and boundary conditions. When a string is excited, it oscillates freely between the bridge saddle and the fretted position, producing a fundamental frequency largely governed by the classical wave equation:

$$ f_n = \frac{n}{2L}\sqrt{\frac{T}{\mu}} $$

where $f_n$ represents the frequency of the $n^{\text{th}}$ harmonic, $L$ is the active vibrating length, $T$ points to the string tension, and $\mu$ specifies linear mass density. 

However, if the action (the static clearance between the string and the frets) is insufficiently high relative to the string’s maximal amplitude of displacement, or if a fret crown is uneven, the vibrating string will violently collide with an adjacent "dormant" fret during its steady-state sustain.

Mechanically, this collision is inelastic and introduces a highly non-linear, transient constraint into the boundary conditions. This periodic snapping locally truncates the primary transverse waveform and shock-excites higher-order vibrational modes. Acoustically, rather than harmonically reinforcing the fundamental tone, these impacts generate dense, chaotic bursts of high-frequency transients—perceived strictly as "buzz." 

## 2. Signal Processing Methodology

Analysing fret buzz through raw time-domain amplitudes is insufficient because the physical buzz impacts possess significantly lower aggregate energy than the core string displacement. Therefore, frequency-domain analysis is required.

### Attack Transient Isolation 
A heavy pick attack inherently generates broad-spectrum, inharmonic noise as the plectrum releases the string. To prevent this noise floor from falsely registering as fret buzz, the algorithm employs an energy envelope-tracking function to locate the structural max-stress point of the pluck (the primary onset). Time-domain windowing is then applied to skip the first 100 ms (the attack phase), isolating the steady-state "sustain" phase where fret buzz persists.

### Buzz-to-Fundamental Ratio (BFR)
By converting the isolated sustain window into the frequency domain via a Fast Fourier Transform (FFT), we can separate the string's intended pitch from the collision-induced noise. The system filters the energy into two distinct bands:
1. **Fundamental Band:** The narrow frequency bin flanking the expected fundamental frequency ($\pm 50$ Hz).
2. **Buzz Band:** A broad, high-frequency integration window ($2$ kHz – $8$ kHz).

The metric for quality assessment is defined logarithmically as the Buzz-to-Fundamental Ratio (BFR):

$$ BFR = 10 \log_{10} \left( \frac{\sum_{f \in \text{Buzz Band}} |X[f]|^2}{\sum_{f \in \text{Fund Band}} |X[f]|^2} \right) \text{ dB} $$

A greater concentration of high-frequency impact noise relative to the core note shifts the BFR toward 0 dB (positivity), characterising an undesirable note.

## 3. Calibration and Threshold Optimization

The mechanical behaviour of strings varies heavily across the fretboard. Lower frets have larger excursion envelopes (thus lower buzz thresholds), while unwound higher strings transmit stiffer, brighter impacts compared to thick, wound strings. Therefore, a single arbitrary BFR boundary (e.g. $-15$ dB) cannot robustly classify all cases.

To deploy this logic as a reliable inspection tool, empirical calibration must be executed. 

### Dataset Formulation
A balanced dataset comprising both intentionally clean and intentionally buzzing mechanical strikes is recorded across:
- **6 Strings** ($E_2, A_2, D_3, G_3, B_3, E_4$)
- **12 Frets** (from the nut to the octave)

Each recording must be labeled explicitly regarding its string, fret, and buzz state (e.g., `A2_3_clean.wav` or `E2_7_buzz.wav`). This formatting triggers the analytical engine to recalculate the expected fundamental target dynamically using standardized equal temperament pitch math for each sample.

### Classification Optimization
For every sample, the experimental BFR is extracted and logged against its true physical state ($0 = \text{Clean}$, $1 = \text{Buzz}$). The optimal discrimination threshold boundary is ascertained by sweeping a linear classifier mathematically across the entire recorded BFR range:

$$ \text{Pred}_i(t) = \begin{cases} 
1 & \text{if BFR}_i \geq t \\
0 & \text{if BFR}_i < t
\end{cases} $$

By maximizing the statistical accuracy, $A(t) = \frac{\text{Correct Predictions}}{\text{Total Samples}}$, the algorithm identifies the exact decibel threshold that best separates the structural dynamics of clean string vibration from fret interference. 
