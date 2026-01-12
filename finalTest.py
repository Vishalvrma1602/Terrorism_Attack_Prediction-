# --------------------------------------------------------------
#  FINAL: Both Charts + FULL WEAPON NAMES in Pie
# --------------------------------------------------------------

import os
import pickle
import warnings
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings('ignore')

# ----------------------- CONFIG -----------------------
FILE_PATH = r"c:\Users\visha\OneDrive\Desktop\Project\Prediction\Test.csv"
MODEL_CACHE = "terrorism_models.pkl"
MIN_SAMPLES_WEAPON = 5

# ----------------------- LOAD & PREP -----------------------
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"File not found: {FILE_PATH}")

df = pd.read_csv(FILE_PATH)
df = df[df['country'] == 92].copy()
df = df[df['iyear'] >= df['iyear'].max() - 5]

required = ['iyear','imonth','iday','attacktype1','targtype1','weaptype1',
            'nkill','nwound','ishostkid','multiple','suicide',
            'provstate','gname','city','success']
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing: {missing}")

# Fill missing
for c in ['iyear','imonth','iday','nkill','nwound']:
    df[c].fillna(df[c].median(), inplace=True)
for c in ['attacktype1','targtype1','weaptype1','ishostkid','multiple',
          'suicide','provstate','gname','city']:
    df[c].fillna(df[c].mode()[0], inplace=True)

# Encode
encoders = {}
for c in ['attacktype1','targtype1','weaptype1','ishostkid','multiple',
          'suicide','provstate','gname','city']:
    le = LabelEncoder()
    df[f"{c}_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

# Drop rare weapons
value_counts = df['weaptype1_enc'].value_counts()
rare = value_counts[value_counts < MIN_SAMPLES_WEAPON].index
if len(rare):
    print(f"Dropping {len(rare)} rare weapon types.")
    df = df[~df['weaptype1_enc'].isin(rare)].copy()
    le_w = LabelEncoder()
    df['weaptype1_enc'] = le_w.fit_transform(df['weaptype1'].astype(str))
    encoders['weaptype1'] = le_w

# THIS IS THE KEY: Save original weapon names
weapon_labels = encoders['weaptype1'].classes_  # e.g., ['Explosives', 'Firearms', ...]

# Features
features_success = [
    'iyear','imonth','iday','attacktype1_enc','targtype1_enc','weaptype1_enc',
    'nkill','nwound','ishostkid_enc','multiple_enc','suicide_enc',
    'provstate_enc','gname_enc','city_enc'
]
X_s = df[features_success]
y_s = df['success']
X_w = df[[f for f in features_success if f != 'weaptype1_enc']]
y_w = df['weaptype1_enc']

# ----------------------- TRAIN OR LOAD -----------------------
def train_or_load():
    if os.path.exists(MODEL_CACHE):
        print("Loading cached models...")
        with open(MODEL_CACHE, 'rb') as f:
            return pickle.load(f)

    print("Training models (first run)...")
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42, stratify=y_s)
    model_s = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)
    model_s.fit(X_train_s, y_train_s)

    X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(X_w, y_w, test_size=0.2, random_state=42)
    model_w = HistGradientBoostingClassifier(max_iter=200, max_depth=8, random_state=42)
    model_w.fit(X_train_w, y_train_w)

    cache = {'model_success': model_s, 'model_weapon': model_w}
    with open(MODEL_CACHE, 'wb') as f:
        pickle.dump(cache, f)
    print("Models trained & cached.")
    return cache

cache = train_or_load()
model_success = cache['model_success']
model_weapon = cache['model_weapon']

# ----------------------- PREDICT -----------------------
def predict_success(state, date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if dt <= datetime.now(): raise ValueError("Future date required.")
    yr, mo, dy = dt.year, dt.month, dt.day
    state_df = df[df['provstate'] == state]
    if state_df.empty: raise ValueError("No data")

    sample = {k: state_df[k].mode()[0] if 'enc' in k else state_df[k].median() 
              for k in features_success}
    sample.update({'iyear': yr, 'imonth': mo, 'iday': dy,
                   'provstate_enc': encoders['provstate'].transform([state])[0]})
    sample_df = pd.DataFrame([sample], columns=features_success)
    return round(model_success.predict_proba(sample_df)[0, 1] * 100, 2)

def predict_weapon_pie(state, date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    yr, mo, dy = dt.year, dt.month, dt.day
    state_df = df[df['provstate'] == state]
    sample = {k: state_df[k].mode()[0] if 'enc' in k else state_df[k].median() 
              for k in X_w.columns}
    sample.update({'iyear': yr, 'imonth': mo, 'iday': dy,
                   'provstate_enc': encoders['provstate'].transform([state])[0]})
    sample_df = pd.DataFrame([sample], columns=X_w.columns)
    probs = model_weapon.predict_proba(sample_df)[0] * 100
    idx = np.argsort(probs)[::-1]
    
    # FULL WEAPON NAMES
    labels = [weapon_labels[i] for i in idx]  # <-- THIS IS WHAT YOU WANT
    probs = probs[idx]
    
    if len(labels) > 5:
        labels = labels[:5] + ['Others']
        probs = np.append(probs[:5], probs[5:].sum())
    return labels, probs

# ----------------------- COMBINED PLOT (SIDE-BY-SIDE) -----------------------
def plot_combined(state, date_str):
    states = encoders['provstate'].classes_
    success_probs = [predict_success(s, date_str) for s in states]
    weapon_names, weapon_probs = predict_weapon_pie(state, date_str)  # FULL NAMES

    fig = plt.figure(figsize=(18, 8))

    # Bar Chart
    ax1 = fig.add_subplot(1, 2, 1)
    bars = ax1.bar(states, success_probs, color='#1f77b4', edgecolor='black')
    ax1.set_title(f"Attack Success Probability on {date_str}", fontsize=14)
    ax1.set_ylabel("Probability (%)")
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis='x', rotation=45)
    for b, v in zip(bars, success_probs):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{v:.1f}", ha='center', fontsize=9)

    # Pie Chart WITH FULL WEAPON NAMES
    ax2 = fig.add_subplot(1, 2, 2)
    wedges, texts, autotexts = ax2.pie(
        weapon_probs,
        labels=weapon_names,           # FULL NAMES HERE
        autopct='%1.1f%%',
        startangle=90,
        colors=plt.cm.tab20.colors,
        textprops={'fontsize': 11, 'weight': 'bold'}
    )
    ax2.set_title(f"Weapon Type in {state} on {date_str}", fontsize=14)

    plt.tight_layout()
    plt.show()

# ----------------------- INTERACTIVE -----------------------
print("\n" + "="*85)
print("   BOTH CHARTS + FULL WEAPON NAMES IN PIE (SIDE-BY-SIDE)")
print("="*85)

while True:
    try:
        state = input("\nEnter Indian state (or 'quit'): ").strip()
        if state.lower() in {'quit', 'q', 'exit'}: break
        date = input("Enter future date (YYYY-MM-DD): ").strip()
        prob = predict_success(state, date)
        print(f"\nSuccess probability in **{state}** on **{date}**: **{prob}%**")
        plot_combined(state, date)
    except Exception as e:
        print(f"Error: {e}")

plt.close('all')
print("\nThank you! Goodbye.")