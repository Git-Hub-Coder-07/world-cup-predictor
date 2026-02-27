import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Load and Clean Data
df = pd.read_csv('WorldCupMatches.csv')
# Remove empty rows and missing attendance values
df = df.dropna(subset=['Attendance', 'Home Team Name', 'Away Team Name', 'Stage', 'Year'])

# Clean team names (remove artifacts like 'rn">')
df['Home Team Name'] = df['Home Team Name'].str.replace('rn">', '')
df['Away Team Name'] = df['Away Team Name'].str.replace('rn">', '')

# 2. Preprocessing
le_stage = LabelEncoder()
le_home = LabelEncoder()
le_away = LabelEncoder()

df['Stage_Enc'] = le_stage.fit_transform(df['Stage'])
df['Home_Enc'] = le_home.fit_transform(df['Home Team Name'])
df['Away_Enc'] = le_away.fit_transform(df['Away Team Name'])

# 3. Features and Target
X = df[['Year', 'Stage_Enc', 'Home_Enc', 'Away_Enc']]
y = df['Attendance']

# 4. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Save Model and Encoders for Streamlit
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump({
        'stage': le_stage, 
        'home': le_home, 
        'away': le_away,
        'stages_list': list(le_stage.classes_),
        'teams_list': sorted(list(set(df['Home Team Name'].unique()) | set(df['Away Team Name'].unique())))
    }, f)

print("Model and encoders saved successfully!")