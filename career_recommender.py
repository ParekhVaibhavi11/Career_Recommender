import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# --- Config ---
DATA_FILE = "data.csv"
MODEL_FILE = "career_recommendation_model.pkl"

# --- Train the model ---
def create_and_train_model():
    print(f"📂 Loading dataset: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)

    # Clean skills text
    df['skills'] = df['skills'].str.lower().str.replace(r'\s+', ' ', regex=True)

    # Features & Target
    X = df[['skills', 'education']]
    y = df['target_career']

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("skills_vec", TfidfVectorizer(stop_words="english"), "skills"),
            ("edu_ohe", OneHotEncoder(handle_unknown="ignore"), ["education"])
        ]
    )

    # Model pipeline
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))
    ])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("⚡ Training model...")
    model_pipeline.fit(X_train, y_train)

    # Evaluate
    acc = model_pipeline.score(X_test, y_test)
    print(f"✅ Training complete. Accuracy on test set: {acc:.2f}")

    # Save model
    joblib.dump(model_pipeline, MODEL_FILE)
    print(f"💾 Model saved as {MODEL_FILE}")

# --- Show available options ---
def get_available_options():
    df = pd.read_csv(DATA_FILE)

    education_options = sorted(df['education'].unique().tolist())

    all_skills = df['skills'].str.split(',').explode().str.strip().str.title().unique().tolist()
    top_skills = sorted(all_skills)[:]  # show all for simplicity

    return top_skills, education_options

# --- Prediction ---
def predict_career(user_skills_list, user_education):
    if not os.path.exists(MODEL_FILE):
        print("❌ Model not found. Please train first.")
        return

    model = joblib.load(MODEL_FILE)

    user_skills_str = ", ".join([s.lower().strip() for s in user_skills_list])
    user_input = pd.DataFrame({
        "skills": [user_skills_str],
        "education": [user_education]
    })

    pred = model.predict(user_input)[0]
    print(f"\n🎯 Predicted Best Career: {pred}")

    # Top 3 recommendations
    proba = model.predict_proba(user_input)[0]
    results = pd.DataFrame({
        "Career": model.classes_,
        "Probability": proba
    }).sort_values(by="Probability", ascending=False).head(3)

    print("\nTop 3 Career Recommendations:")
    for _, row in results.iterrows():
        print(f" - {row['Career']:<30} {row['Probability']*100:.2f}%")

# --- Main program ---
def main():
    if not os.path.exists(MODEL_FILE):
        print("🚀 Training new model...")
        create_and_train_model()

    print("\n🔹 Welcome to Career Recommender 🔹")

    top_skills, education_options = get_available_options()

    print("\nAvailable Skills Examples:")
    print(", ".join(top_skills))

    print("\nAvailable Education Levels:")
    print(", ".join(education_options))

    while True:
        # User input
        skills_input = input("\nEnter your skills (comma separated):\n> ").strip()
        if not skills_input:
            print("⚠️ Skills cannot be empty.")
            continue
        user_skills = [s.strip() for s in skills_input.split(',')]

        user_education = input("\nEnter your highest education level:\n> ").strip()
        if not user_education:
            print("⚠️ Education cannot be empty.")
            continue

        # Predict
        predict_career(user_skills, user_education)

        cont = input("\nDo you want to try again? (y/n): ").lower()
        if cont != "y":
            break

if __name__ == "__main__":
    main()
