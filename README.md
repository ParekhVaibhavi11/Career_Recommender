# Career Recommender System

The Career Recommender System is a Python-based machine learning project designed to suggest the most suitable career paths for users based on their skills and education level. It uses text processing and classification techniques to analyze user input and predict the best-fit career options from a given dataset.

---

## How It Works
The program reads data from a CSV file containing examples of different skills, education levels, and corresponding career roles. Using this data, it trains a Random Forest model that can later be used to make predictions.

When executed, the system:
- Prompts the user to enter their skills and highest education level.
- Processes the entered data using TF-IDF Vectorization for skills and OneHot Encoding for education.
- Predicts the best possible career and displays the top three career recommendations with their probability percentages.

**Example:**
Input:
Skills: Python, Machine Learning, Data Analysis
Education: Bachelors

Output:
Predicted Career: Data Scientist
Top 3 Recommendations:

Data Scientist (82%)

Data Analyst (10%)

AI Engineer (8%)


---

## What I Learned
Through this project, I learned how to:
- Handle real-world datasets using pandas.
- Apply text vectorization techniques like TF-IDF for feature extraction.
- Implement preprocessing and modeling pipelines using scikit-learn.
- Train, evaluate, and save machine learning models.
- Build an end-to-end data-driven system that connects input, model, and output effectively.

---

**Developed by:** Parekh Vaibhavi  
[LinkedIn](https://www.linkedin.com/in/parekh-vaibhavi-88aa2a283/)
