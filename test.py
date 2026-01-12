import os
import pickle
import warnings
from datetime import datetime, date
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk, messagebox
from tkcalendar import DateEntry
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier  

warnings.filterwarnings('ignore')

FILE_PATH = r"c:\Users\visha\OneDrive\Desktop\Project\Prediction\Test.csv"
MODEL_CACHE = "terrorism_models.pkl"
MIN_SAMPLES_WEAPON = 5

COMMON_WEAPONS = [
    "AK-47 / Assault Rifle",
    "Grenade",
    "Rocket Launcher (RPG)",
    "Hand Gun / Pistol",
    "Molotov Cocktail",
    "IED (Improvised Bomb)",
    "Landmine",
    "Sniper Rifle",
    "Knife / Melee",
    "Suicide Vest"
]
BASE_WEAPON_PROB = np.array([25, 18, 12, 10, 8, 15, 5, 3, 2, 2])
BASE_WEAPON_PROB = BASE_WEAPON_PROB / BASE_WEAPON_PROB.sum() * 100

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"File not found: {FILE_PATH}")

df = pd.read_csv(FILE_PATH)
df = df[df['country'] == 92].copy()  # India
df = df[df['iyear'] >= df['iyear'].max() - 5]

required = ['iyear','imonth','iday','attacktype1','targtype1','weaptype1',
            'nkill','nwound','ishostkid','multiple','suicide',
            'provstate','gname','city','success']
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

for c in ['iyear','imonth','iday','nkill','nwound']:
    df[c].fillna(df[c].median(), inplace=True)
for c in ['attacktype1','targtype1','weaptype1','ishostkid','multiple',
          'suicide','provstate','gname','city']:
    df[c].fillna(df[c].mode()[0], inplace=True)

encoders = {}
for c in ['attacktype1','targtype1','weaptype1','ishostkid','multiple',
          'suicide','provstate','gname','city']:
    le = LabelEncoder()
    df[f"{c}_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

value_counts = df['weaptype1_enc'].value_counts()
rare = value_counts[value_counts < MIN_SAMPLES_WEAPON].index
if len(rare):
    df = df[~df['weaptype1_enc'].isin(rare)].copy()
    le_w = LabelEncoder()
    df['weaptype1_enc'] = le_w.fit_transform(df['weaptype1'].astype(str))
    encoders['weaptype1'] = le_w

weapon_labels = encoders['weaptype1'].classes_

features_success = [
    'iyear','imonth','iday','attacktype1_enc','targtype1_enc','weaptype1_enc',
    'nkill','nwound','ishostkid_enc','multiple_enc','suicide_enc',
    'provstate_enc','gname_enc','city_enc'
]
X_s = df[features_success]
y_s = df['success']

X_w = df[[f for f in features_success if f != 'weaptype1_enc']]
y_w = df['weaptype1_enc']

def train_or_load():
    if os.path.exists(MODEL_CACHE):
        try:
            with open(MODEL_CACHE, 'rb') as f:
                cache = pickle.load(f)
            if 'model_success' in cache and 'model_weapon' in cache:
                print("Models loaded from cache.")
                return cache
            else:
                print("Cache corrupted. Retraining...")
        except Exception as e:
            print(f"Cache load failed: {e}. Retraining...")

    print("Training new models...")
    if len(X_s) < 10 or len(X_w) < 10:
        raise ValueError("Not enough data to train models.")

    X_train_s, _, y_train_s, _ = train_test_split(X_s, y_s, test_size=0.2, random_state=42, stratify=y_s)
    model_s = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)
    model_s.fit(X_train_s, y_train_s)

    X_train_w, _, y_train_w, _ = train_test_split(X_w, y_w, test_size=0.2, random_state=42)
    model_w = HistGradientBoostingClassifier(max_iter=200, max_depth=8, random_state=42)
    model_w.fit(X_train_w, y_train_w)

    cache = {'model_success': model_s, 'model_weapon': model_w}
    with open(MODEL_CACHE, 'wb') as f:
        pickle.dump(cache, f)
    print("Models trained and saved.")
    return cache

cache = train_or_load()
model_success = cache['model_success']
model_weapon = cache['model_weapon']

def predict_realistic_weapons(state: str, date_str: str):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    yr, mo, dy = dt.year, dt.month, dt.day
    state_df = df[df['provstate'] == state] if state in df['provstate'].values else df
    sample = {k: state_df[k].mode()[0] if 'enc' in k else state_df[k].median() for k in X_w.columns}
    sample.update({'iyear': yr, 'imonth': mo, 'iday': dy,
                   'provstate_enc': encoders['provstate'].transform([state])[0]})
    sample_df = pd.DataFrame([sample], columns=X_w.columns)
    
    model_probs = model_weapon.predict_proba(sample_df)[0]
    hist_counts = state_df['weaptype1'].value_counts(normalize=True)
    hist_probs = np.array([hist_counts.get(w, 0.01) for w in weapon_labels])
    final_main = 0.4*model_probs + 0.4*hist_probs + 0.2*(1/len(weapon_labels))
    final_main /= final_main.sum()

    mapping = {
        'Firearms': ['AK-47 / Assault Rifle', 'Hand Gun / Pistol', 'Sniper Rifle'],
        'Explosives': ['Grenade', 'IED (Improvised Bomb)', 'Landmine', 'Rocket Launcher (RPG)'],
        'Incendiary': ['Molotov Cocktail'],
        'Melee': ['Knife / Melee'],
        'Vehicle': ['Suicide Vest'],
    }
    weapon_probs = np.zeros(len(COMMON_WEAPONS))
    for i, main_w in enumerate(weapon_labels):
        subs = mapping.get(main_w, [])
        if subs:
            p = final_main[i] / len(subs)
            for sub in subs:
                weapon_probs[COMMON_WEAPONS.index(sub)] += p

    weapon_probs = weapon_probs*0.8 + BASE_WEAPON_PROB*0.2
    weapon_probs = np.maximum(weapon_probs, 2.0)
    weapon_probs = weapon_probs / weapon_probs.sum() * 100
    idx = np.argsort(weapon_probs)[::-1]
    labels = [COMMON_WEAPONS[i] for i in idx[:7]]
    probs = weapon_probs[idx[:7]].tolist()
    return labels, probs

FORCE_UNITS = ["State Police","CRPF","CISF","SSB","ITBP","Army","Airforce","NSG","SPG","Bomb Squad","Medical Staff"]

def recommend_forces(risk_pct: float):
    if risk_pct < 30:
        alloc = [30,15,5,5,5,0,0,0,0,10,30]
    elif risk_pct < 60:
        alloc = [20,25,10,5,5,5,0,5,0,20,5]
    elif risk_pct < 80:
        alloc = [15,20,10,5,5,15,10,15,0,20,5]
    else:
        alloc = [10,15,10,5,5,20,15,20,10,25,5]
    total = sum(alloc)
    return FORCE_UNITS, [round(x/total*100,1) for x in alloc]

def predict_success(state: str, date_str: str) -> float:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if dt.date() <= date.today():
        return 10.0
    yr, mo, dy = dt.year, dt.month, dt.day
    state_df = df[df['provstate'] == state] if state in df['provstate'].values else df
    sample = {k: state_df[k].mode()[0] if 'enc' in k else state_df[k].median() for k in features_success}
    sample.update({'iyear': yr, 'imonth': mo, 'iday': dy,
                   'provstate_enc': encoders['provstate'].transform([state])[0]})
    sample_df = pd.DataFrame([sample], columns=features_success)
    return round(model_success.predict_proba(sample_df)[0,1]*100, 2)

class TerrorismGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Terrorism Risk & Tactical Predictor")
        self.geometry("1600x900")
        self.configure(bg="#f4f6f9")

        input_frame = ttk.LabelFrame(self, text=" Input Controls ", padding=20)
        input_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nw")
        input_frame.config(width=360, height=300)
        input_frame.grid_propagate(False)

        ttk.Label(input_frame, text="State:", font=("Helvetica", 13, "bold")).grid(row=0, column=0, sticky='w', pady=8)
        self.states = sorted(encoders['provstate'].classes_)
        self.state_var = tk.StringVar(value=self.states[0] if self.states else "")
        state_cb = ttk.Combobox(input_frame, textvariable=self.state_var, values=self.states,
                                state="readonly", width=35, font=("Helvetica", 11))
        state_cb.grid(row=1, column=0, pady=5, sticky='w')

        ttk.Label(input_frame, text="Future Date:", font=("Helvetica", 13, "bold")).grid(row=2, column=0, sticky='w', pady=8)
        self.date_entry = DateEntry(input_frame, date_pattern='yyyy-mm-dd',
                                    mindate=date.today() + pd.Timedelta(days=1),
                                    font=("Helvetica", 11), width=20)
        self.date_entry.grid(row=3, column=0, pady=5, sticky='w')

        predict_btn = ttk.Button(input_frame, text="PREDICT", command=self.run_prediction,
                                 style="Big.TButton")
        predict_btn.grid(row=4, column=0, pady=25)
        style = ttk.Style()
        style.configure("Big.TButton", font=("Helvetica", 12, "bold"), padding=10)

        self.result_lbl = tk.Label(self, text="", font=("Helvetica", 12, "bold"), bg="#f4f6f9", fg="#c0392b")
        self.result_lbl.grid(row=0, column=0, columnspan=1, pady=(320, 0), sticky='w', padx=5)
        self.top_weapon_lbl = tk.Label(self, text="", font=("Helvetica", 12, "bold"), bg="#f4f6f9", fg="#27ae60")
        self.top_weapon_lbl.grid(row=0, column=0, columnspan=1, pady=(380, 0), sticky='w', padx=5)
        self.force_lbl = tk.Label(self, text="", font=("Helvetica", 12, "bold"), bg="#f4f6f9", fg="#8e44ad")
        self.force_lbl.grid(row=0, column=0, columnspan=1, pady=(410, 0), sticky='w', padx=5)

        self.bar_frame = ttk.LabelFrame(self, text=" State-wise Attack Risk ", padding=10)
        self.bar_frame.grid(row=0, column=1, rowspan=4, padx=10, pady=15, sticky="nsew")
        self.weapon_frame = ttk.LabelFrame(self, text=" Likely Weapons ", padding=10)
        self.weapon_frame.grid(row=0, column=2, padx=10, pady=15, sticky="nsew")
        self.force_frame = ttk.LabelFrame(self, text=" Force Deployment ", padding=10)
        self.force_frame.grid(row=1, column=2, padx=10, pady=15, sticky="nsew")

        self.grid_columnconfigure(0, minsize=340)
        self.grid_columnconfigure(1, weight=3)
        self.grid_columnconfigure(2, weight=2)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.fig_bar = Figure(figsize=(9, 7), dpi=100)
        self.canvas_bar = FigureCanvasTkAgg(self.fig_bar, self.bar_frame)
        self.canvas_bar.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_weapon = Figure(figsize=(6, 6), dpi=100)
        self.canvas_weapon = FigureCanvasTkAgg(self.fig_weapon, self.weapon_frame)
        self.canvas_weapon.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_force = Figure(figsize=(6, 6), dpi=100)
        self.canvas_force = FigureCanvasTkAgg(self.fig_force, self.force_frame)
        self.canvas_force.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def run_prediction(self):
        state = self.state_var.get().strip()
        date_str = self.date_entry.get()
        if not state:
            messagebox.showerror("Error", "Select a state.")
            return
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except:
            messagebox.showerror("Error", "Invalid date.")
            return

        self.result_lbl.config(text="Analyzing...")
        self.update_idletasks()

        try:
            all_states = encoders['provstate'].classes_
            success_probs = [predict_success(s, date_str) for s in all_states]
            sel_prob = predict_success(state, date_str)
            w_labels, w_probs = predict_realistic_weapons(state, date_str)
            f_labels, f_alloc = recommend_forces(sel_prob)
            top_force = f_labels[np.argmax(f_alloc)]
            top_f_pct = max(f_alloc)

            self.result_lbl.config(text=f"{state} | {date_str} → RISK: {sel_prob:.1f}%")
            self.top_weapon_lbl.config(text=f"TOP WEAPON: {w_labels[0]} ({w_probs[0]:.1f}%)")
            self.force_lbl.config(text=f"LEAD FORCE: {top_force} ({top_f_pct:.1f}%)")

            self.fig_bar.clear()
            ax1 = self.fig_bar.add_subplot(111)
            bars = ax1.bar(all_states, success_probs,width=0.5, color='#3498db', edgecolor='black')
            ax1.set_title("State-wise Risk", fontsize=15, fontweight='bold')
            ax1.set_ylabel("Risk (%)")
            ax1.set_ylim(0, 100)
            ax1.set_xticklabels(all_states, rotation=60, ha='right', fontsize=9)
            for b, v in zip(bars, success_probs):
                ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                         f"{v:.1f}", ha='center', fontsize=9)
            bars[list(all_states).index(state)].set_color('#e74c3c')
            self.fig_bar.subplots_adjust(bottom=0.30)
            self.fig_bar.tight_layout()
            self.canvas_bar.draw()

            self.fig_weapon.clear()
            ax2 = self.fig_weapon.add_subplot(111)
            ax2.pie(w_probs, labels=w_labels, autopct='%1.1f%%', startangle=90,
                    colors=plt.cm.tab20.colors, textprops={'fontsize':8,'weight':'bold'})
            ax2.set_title("Likely Weapons", fontsize=15, fontweight='bold')
            self.canvas_weapon.draw()

            self.fig_force.clear()
            ax3 = self.fig_force.add_subplot(111)
            ax3.pie(f_alloc, labels=f_labels, autopct='%1.1f%%', startangle=90,
                    colors=plt.cm.Set3.colors, textprops={'fontsize':10,'weight':'bold'})
            level = ["LOW","MED","HIGH","CRITICAL"][min(int(sel_prob//30),3)]
            ax3.set_title(f"Force Plan – {level}", fontsize=15, fontweight='bold')
            self.canvas_force.draw()

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    app = TerrorismGUI()
    app.mainloop()