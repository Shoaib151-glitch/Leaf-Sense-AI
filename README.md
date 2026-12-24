# LeafSense AI - Cotton & Wheat Leaf Disease Detection

## Step 1: Train the model (Kaggle, free)
1. Sign in at kaggle.com and verify your phone number (needed for GPU and Internet).
2. Create > New Notebook > File > Import Notebook > upload `LeafSense_Training.ipynb`.
3. Add Input: search and add `dhamur/cotton-plant-disease` and `kushagra3204/wheat-plant-diseases`.
4. Settings: Accelerator = GPU T4, Internet = On. Click Run All.
5. When finished, download `leafsense_model.zip` from the Output panel.

## Step 2: Run the website (Windows)
1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH").
2. Extract this project. Extract `leafsense_model.zip` INTO the `model` folder.
3. Double-click `run.bat`. The site opens at http://127.0.0.1:5000 (refresh if it loads too early).

## Accounts
The first account you register becomes the **admin**; later accounts are normal users. Users see only their own scans. Admins also see every scan, the user list, the RL agent page and can delete users.

## Free online deployment (Render)
1. Upload this folder to a GitHub repository (the `data` folder is ignored on purpose).
2. On render.com: New > Web Service > connect the repository.
3. Build command: `pip install -r requirements.txt gunicorn`
4. Start command: `gunicorn app:app --workers 1 --timeout 120`
5. Environment variables: `PYTHON_VERSION` = `3.11.9`, `ADMIN_USERNAME` = the username you will register as admin, `SECRET_KEY` = any long random text.
6. Free plan: the site sleeps after 15 minutes (first load takes about a minute) and the filesystem is not kept, so accounts, history and uploads are lost on restart. Register the admin again after each restart.

## Free online deployment (Railway)
Files must be in the repository root (app.py, requirements.txt, Procfile, model/ ...), not inside another folder.
Variables: `ADMIN_USERNAME`, `SECRET_KEY`. Railway: Settings > Networking > Generate Domain. Data is lost on redeploy unless a Volume is mounted and `DATA_DIR` points to it.

## Features
Photo upload, drag and drop, camera capture, crop filter, top-3 predictions, confidence score,
"no leaf" rejection, low-confidence warning, heatmap, English/Urdu advice, commonly used treatment (active ingredient, no dose), read aloud, printable report, history with search,
CSV export, dashboard, reinforcement learning agent (learns from Correct/Wrong feedback), disease library, model performance page.

## Limitations
- Only cotton and wheat, and only the classes in the training data.
- Not hardened for the public internet: no HTTPS, password reset or login rate limit.
- The "no leaf" check uses colour only, so some green non-leaf photos can pass.
- Lab-style datasets score higher than real field photos.
