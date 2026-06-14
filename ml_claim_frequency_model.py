import pandas as pd
import random
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = []

for i in range(1000):

    age = random.randint(18,80)

    prior_claims = random.randint(0,5)

    mileage = random.randint(5000,25000)

    claim_frequency = (
        prior_claims * 0.7
        + (mileage / 10000) * 0.2
        + random.uniform(0,1)
    )

    data.append([
        age,
        prior_claims,
        mileage,
        round(claim_frequency,2)
    ])

df = pd.DataFrame(
    data,
    columns=[
        "Age",
        "Prior_Claims",
        "Annual_Mileage",
        "Claim_Frequency"
    ]
)

X = df[
    [
        "Age",
        "Prior_Claims",
        "Annual_Mileage"
    ]
]

y = df["Claim_Frequency"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

predictions = model.predict(X_test)

df["Predicted_Frequency"] = model.predict(X)

df.to_excel(
    "ml_claim_frequency_model.xlsx",
    index=False
)

print("Machine learning model created successfully.")
print(df.head())