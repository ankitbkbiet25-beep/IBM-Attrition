import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler,OneHotEncoder,OrdinalEncoder,PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
import shap
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import joblib


df=pd.read_csv(r"D:\4projects\ibm\ibm_dataset.csv")
df=df.drop_duplicates(inplace=True)
column_removed=["Over18","EmployeeCount","EmployeeNumber","StandardHours"]
df.drop(columns=column_removed,inplace=True)

X=df.drop("Attrition",axis=1)
y=df["Attrition"].map({"Yes":1,"No":0})

categorical_features=["BusinessTravel","Department","EducationField","Gender","JobRole","MaritalStatus","OverTime"]
ordinal_features=["Education","EnvironmentSatisfaction","JobInvolvement","JobLevel","JobSatisfaction","PerformanceRating","RelationshipSatisfaction","StockOptionLevel","WorkLifeBalance"]
numeric_features=["Age","DailyRate","DistanceFromHome","HourlyRate","MonthlyIncome","NumCompaniesWorked","PercentSalaryHike","TotalWorkingYears","TrainingTimesLastYear","YearsAtCompany","YearsInCurrentRole","YearsSinceLastPromotion","YearsWithCurrManager"]

ordinal_mappings = {"Education": ["Below College","College","Bachelor","Master","Doctor"],
    "EnvironmentSatisfaction": ["Low", "Medium", "High", "Very High"],
    "JobInvolvement": ["Low", "Medium", "High", "Very High"],
    "JobLevel": [1, 2, 3, 4, 5],
    "JobSatisfaction": ["Low", "Medium", "High", "Very High"],
    "PerformanceRating": ["Low", "Good", "Excellent", "Outstanding"],
    "RelationshipSatisfaction": ["Low", "Medium", "High", "Very High"],
    "StockOptionLevel": [0, 1, 2, 3],
    "WorkLifeBalance": ["Bad", "Good", "Better", "Best"]
}


num_pipeline=Pipeline([("imputer",SimpleImputer(strategy="median")),("scalar",RobustScaler()),("skew",PowerTransformer(method="yeo-johnson"))])
cat_pipeline=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",drop="first"))])
ordinal_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(categories=[
        ordinal_mappings["Education"],
        ordinal_mappings["EnvironmentSatisfaction"],
        ordinal_mappings["JobInvolvement"],
        ordinal_mappings["JobLevel"],
        ordinal_mappings["JobSatisfaction"],
        ordinal_mappings["PerformanceRating"],
        ordinal_mappings["RelationshipSatisfaction"],
        ordinal_mappings["StockOptionLevel"],
        ordinal_mappings["WorkLifeBalance"]
    ]))
])

preprocessor=ColumnTransformer(transformers=[("num",num_pipeline,numeric_features),("cat",cat_pipeline,categorical_features),("ord",ordinal_pipeline,ordinal_features)])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42,shuffle=True)

st=SMOTETomek(sampling_strategy="minority")
X_train,y_train=st.fit_resample(X_train,y_train)
X_train_transformed=preprocessor.fit_transform(X_train)

feature_names=(numeric_features+list(preprocessor.named_transformers_['cat'].named_steps['onehot'].get_features_names_out(categorical_features))+ordinal_features)
log_reg=LogisticRegression(max_iter=1000,random_state=42)
log_reg.fit(X_train_transformed,y_train)

explainer=shap.LinearExplainer(log_reg,X_train_transformed)
shap_values=explainer.shap_values(X_train_transformed)
shap_values_all=pd.DataFrame(np.abs(shap_values.values),columns=feature_names)

joblib.dump(shap_values_all,"model_resources/shap_values_logreg.pkl")

feature_importance=np.abs(shap_values.values).mean(axis=0)
shap_ranking=pd.series(feature_importance,index=feature_names).sort_values(ascending=False)

excluded = {"num__HourlyRate", "num__DailyRate"}
selected_features = []
for feature in shap_ranking["feature"]:
    if feature not in excluded:
        selected_features.append(feature)
    if len(selected_features) == 15:
        break
print("Top selected features")

df_encoded=pd.get_dummies(df,column=categorical_features,drop_first=False)
df_reduced=df_encoded[selected_features]

