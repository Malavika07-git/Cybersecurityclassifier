import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

st.title("🔐 Cybersecurity Traffic Classifier")
st.write("Classify network traffic as Normal or Malicious using ML")

# --- Load Dataset ---
st.write("### Loading NSL-KDD Dataset...")
train_data = pd.read_csv("KDDTrain+.csv")
test_data = pd.read_csv("KDDTest+.csv")

st.write("### Training Data Preview")
st.dataframe(train_data.head())

# --- Preprocessing ---
X_train = train_data.iloc[:, :-1]
y_train = train_data.iloc[:, -1]

X_test = test_data.iloc[:, :-1]
y_test = test_data.iloc[:, -1]

# Convert categorical features if needed
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

# Align columns (important when using get_dummies)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# --- Train Model ---
st.write("### Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
st.write("### Classification Report")
st.text(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# --- Manual Input (Optional Demo) ---
st.write("### Try Manual Input")
sample_input = {}
for col in X_train.columns[:10]:  # limit to first 10 features for demo
    sample_input[col] = st.number_input(f"{col}", value=float(X_train[col].mean()))
if st.button("Predict Traffic Type"):
    sample_df = pd.DataFrame([sample_input])
    prediction = model.predict(sample_df)[0]
    st.success(f"Prediction: {prediction}")