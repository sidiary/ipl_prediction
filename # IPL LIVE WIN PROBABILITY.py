# IPL LIVE WIN PROBABILITY

import pandas as pd 
df = pd.read_csv("ipl_2025_deliveries_cleaned.csv")


# Compute cumulative stats

df["runs_cum"] = df.groupby(["match_id", "inning"])["total_runs"].cumsum()
df["wickets_cum"] = df.groupby(["match_id", "inning"])["is_wicket"].cumsum()


# Extract target (1st innings score)


first_innings_score = df[df["inning"] == 1].groupby("match_id")["total_runs"].sum()
df = df.merge(first_innings_score.rename("target"), on="match_id")


# Features for 2nd innings


df["runs_required"] = df["target"] - df["runs_cum"]
df["balls_bowled"] = (df["over"] - 1) * 6 + df["ball"]
df["balls_left"] = 120 - df["balls_bowled"]


# Run rate features


df["current_rr"] = df["runs_cum"] / (df["balls_bowled"] / 6).replace(0, 1)
df["required_rr"] = (df["runs_required"] / (df["balls_left"] / 6)).replace([float("inf"), -float("inf")], 0)

# Win or loss label


final_scores = df.groupby(["match_id", "inning"])["total_runs"].sum().unstack()

winner_df = final_scores.copy()
winner_df["winner_team"] = winner_df.apply(
    lambda x: "Team1" if x[1] > x[2] else "Team2", axis=1
)

df = df.merge(winner_df["winner_team"], on="match_id")
df["win"] = (df["batting_team"] == df["winner_team"]).astype(int)

# Model features


features = [
    "inning",
    "over",
    "ball",
    "runs_cum",
    "wickets_cum",
    "target",
    "runs_required",
    "balls_left",
    "current_rr",
    "required_rr",
]

X = df[features]
y = df["win"]


# Training


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=400)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))


# Live sample prediction


sample = {
    "inning": 2,
    "over": 12,
    "ball": 4,
    "runs_cum": 105,
    "wickets_cum": 3,
    "target": 180,
    "runs_required": 180 - 105,
    "balls_left": 120 - (12*6 + 3),
    "current_rr": 105 / (12.5/6),
    "required_rr": (180 - 105) / ((120 - (12*6+3)) / 6)
}

sample = pd.DataFrame([sample])

prob = model.predict_proba(sample)[0][1]
print(prob)
