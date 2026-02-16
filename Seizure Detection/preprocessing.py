# preprocessing.py

def preprocess(raw, l_freq=1.0, h_freq=70.0, notch_freq=50):
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    raw.notch_filter(freqs=notch_freq, verbose=False)
    return raw
