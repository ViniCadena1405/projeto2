import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

df = pd.DataFrame({"Age": [63, 19, 24],
                   "Height": [2.5, 1.00, 2.0],
                   "Weight": [37.5, 40.0, 23.0],
                   "Gender": [3, 3, 2],
                   "Systolic Bloob Pressure": [2, 2, 1],
                   "Dialostic Blood Pressure": [3, 2, 2],
                   "Cholesterol": [1, 4, 0],
                   "Glucose": [1, 0, 6],
                   "Smoking": [0, 0, 1],
                   "Alcohol Intake": [0, 0, 1],
                   "Physical Activity": [1, 0, 1],
                   "Presence or absence of cardiovascular disease": [0, 1, 1]
})

df["Overweight"] = (df["Weight"] / (df["Height"] ** 2) > 25).astype(int)

df["Cholesterol"] = (df["Cholesterol"]).apply(lambda x: 1 if x <= 1 else (3 if x >= 3 else 2))
df["Glucose"] = (df["Glucose"]).apply(lambda x: 1 if x <= 1 else (3 if x >= 3 else 2))

print(df)

sns.catplot(x = "Age", y = "Weight", kind = "violin", data = df)
plt.title("Gêneros")
plt.show()

df_melt = pd.melt(df, id_vars = ["Age"], value_vars = ["Overweight", "Physical Activity", "Smoking", "Alcohol Intake", "Glucose", "Cholesterol"], 
                  var_name = "dfMelt", value_name = "Value")

print(df_melt)

df_group = df_melt.groupby(["Age", "dfMelt"])["Value"].sum().reset_index()

print(df_group)

df_reformat = df_group.pivot(index = "Age", columns = "dfMelt", values = "Value").reset_index()

df_reformat = df_reformat[["Age", "Overweight", "Physical Activity", "Smoking", "Alcohol Intake", "Glucose", "Cholesterol"]]
df_reformat.columns = ["Age", "newOverweight", "new Physical Activity", "newSmoking", "newAlcohol Intake", "newGlucose", "newCholesterol"]

total = df.groupby("Age")["Presence or absence of cardiovascular disease"].count()

df_reformat["newOverweight"] = df_reformat.apply(lambda r: r["newOverweight"] / total[r["Age"]], axis = 1)

df_reformat["newAlcohol Intake"] = df_reformat.apply(lambda r: r["newAlcohol Intake"] / total[r["Age"]], axis = 1)

df_reformat["newSmoking"] = df_reformat.apply(lambda r: r["newSmoking"] / total[r["Age"]], axis = 1)

df_reformat["new Physical Activity"] = df_reformat.apply(lambda r: r["new Physical Activity"] / total[r["Age"]], axis = 1)

df_reformat["newGlucose"] = df_reformat.apply(lambda r: r["newGlucose"] / total[r["Age"]], axis = 1)

df_reformat["newCholesterol"] = df_reformat.apply(lambda r: r["newCholesterol"] / total[r["Age"]], axis = 1)

print(df_reformat)

long_df = pd.melt(df_reformat, id_vars = ["Age"], 
                  value_vars = ["newOverweight", "new Physical Activity", "newSmoking", "newAlcohol Intake", "newGlucose", "newCholesterol"],
                  var_name = "Variable",
                  value_name = "Value")

sns.catplot(x = "Age", y = "Value", col = "Variable", kind = "bar", data = long_df, sharey = False)
plt.show()

catplot = sns.catplot(x = "Age", y = "Value", col = "Variable", kind = "bar", data = long_df, sharey = False)

catplot.fig.savefig("catplot.png", dpi = 300, bbox_inches = "tight")

image = mpimg.imread("catplot.png")

if image.ndim == 3:
    gray = np.mean(image, axis = 2)
else:
    gray = image

plt.figure(figsize = (6, 6))
plt.imshow(gray, cmap = "coolwarm")
plt.axis("off")
plt.show()
