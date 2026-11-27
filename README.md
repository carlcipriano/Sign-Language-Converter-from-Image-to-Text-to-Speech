# Real-Time Filipino Sign Language Recognition (FSL-105 + MediaPipe + LSTM)

Group Bukas: Delfin Marc, Cipriano Carl, Ricarte Kith

Webcam -> MediaPipe Hands -> hand-landmark features -> sign segmentation -> LSTM/GRU (or SVM/RF
baseline) -> on-screen text, top-3 guesses and offline speech.

Trained on **FSL-105** (Tupal & Cabatuan, De La Salle University): 105 Filipino Sign Language
signs, about 20 four-second videos each, performed by adult deaf signers on a blue background.
License: CC BY 4.0 (give credit). https://data.mendeley.com/datasets/48y2y99mb9/2
(DOI 10.17632/48y2y99mb9.2)

## Setup (Python 3.9-3.12)
```
python -m venv .venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Workflow
1. **Download and unzip** FSL-105 from the link above.
2. **Extract landmarks** (slow, runs once; cached so you can resume):
   ```
   python prepare_fsl105.py --root path/to/FSL-105
   python prepare_fsl105.py --root path/to/FSL-105 --categories GREETING FAMILY   # a subset
   ```
   Subset options (`--labels`, `--categories`) let you keep the project scope small (e.g. 15 signs).
3. **Train**
   ```
   python train_baseline.py --model svm        # reference model (or rf)
   python train_lstm.py                        # main model (--arch gru or cnn also work)
   ```
4. **Evaluate**
   ```
   python evaluate.py                          # FSL-105 test split
   ```
5. **Test on someone the model has never seen** (recommended, see caveat below):
   ```
   python collect_data.py --list
   python collect_data.py --signer carl --signs "HELLO" "THANK YOU" --count 10
   python evaluate.py --own
   ```
6. **Run the live demo**
   ```
   python gui_app.py        # Tkinter window (recommended)
   python app.py            # plain OpenCV window
   ```
   Raise your hands, sign, lower your hands. The app shows the top-3 guesses and speaks the
   answer if confidence >= `CONF_THRESHOLD`.

## Using the GUI (`gui_app.py`)
Pick a model and camera, press **Start camera**, then sign. The window shows the live video with
hand landmarks, the recognized sign with a confidence bar, the top-3 guesses, and a running
sentence you can **Clear**, **Copy** or **Speak**. The confidence slider and the speech checkbox
work while the camera is running. Linux users may need `sudo apt install python3-tk`.

## How it differs from the original proposal
- **Data:** FSL-105 replaces self-recorded clips, so you get 105 signs from real FSL signers.
- **Segment-based recognition** replaces the fixed sliding window. The dataset clips are 4 s
  long with the sign at a variable position, so both training and live use the same rule:
  record from when a hand appears until it leaves, then resample that span to 40 frames.
  The delay after finishing a sign is about 0.5 s (`END_GAP_S`) plus inference time.
- **Wrist position is added** to the features (`USE_POSITION`), because many FSL signs differ by
  where the hands are (face vs chest). Keep your webcam framing similar to the dataset: head and
  upper body visible. Set `USE_POSITION = False` if you move the camera a lot.
- **Augmentation:** rotation, scaling, landmark noise, position shift, left/right mirror (for
  left-handed signers) and speed/crop jitter.
- Metrics now include top-1, top-5 and macro-F1 (the dataset's authors report top-5).

## Caveats
- **Signer independence is not guaranteed.** The dataset's own train/test split may contain the
  same signers in both parts, so test scores can be optimistic. `collect_data.py` + `evaluate.py --own`
  measures accuracy on a real unseen signer, which is the number to report honestly.
- **Webcam vs phone video:** the data was filmed on an iPhone against a blue background. Lighting
  and framing differences will lower live accuracy. Try `FLIP_DATASET_VIDEOS = False` (then re-run
  `prepare_fsl105.py`) if left/right-sensitive signs behave oddly.
- `prepare_fsl105.py` expects `train.csv`/`test.csv` with columns `vid_path,label[,category]`
  (the layout used by the public Hugging Face loader). If your download differs, it falls back to
  using folder names as labels. If hands are visible in every frame of the clips (resting in view),
  hand-based trimming cannot find the start/end, so whole clips are used and the live app only
  classifies at the 4 s limit; the script warns you about this.
- Offline TTS uses your system's voices, which may pronounce Filipino words oddly.

## Citation
Tupal, I. J. L., & Cabatuan, M. K. FSL-105: A dataset for recognizing 105 Filipino sign language
videos. Mendeley Data, V2 (2023). doi:10.17632/48y2y99mb9.2
