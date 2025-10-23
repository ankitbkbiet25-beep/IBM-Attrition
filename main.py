import streamlit as st
from streamlit_extras.metric_cards import style_metric_cards
import pandas as pd
from model_resources.kpi import calculate_kpi
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick
import joblib
import shap

st.set_page_config(page_title="IBM Attrition Dashboard",layout="centered")

st.title("IBM Attrition Dashboard")
st.subheader("Exploring insights & predict attrition risk")

df=pd.read_csv("ibm_dataset.csv")
column_removed=["Over18","EmployeeCount","EmployeeNumber","StandardHours"]
df.drop(columns=column_removed,inplace=True)

model_pipeline=joblib.load("model_resources/Final_xgb_pipeline.pkl")

tab1,tab2=st.tabs(["Data Insights","Prediction"])
with tab1:
    st.subheader("Data Insights")
    kpi=calculate_kpi(df)
        
    def metric_card(label, value):
        st.markdown(f"""
        <div style="
            background: rgba(106, 13, 173, 0.12);
            border: 1px solid rgba(186, 85, 211, 0.3);
            border-radius: 18px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0,0,0,0.05);
            min-width: 200px;       /* fixed min width */
            height: 120px;          /* fixed height */
            display: flex;
            flex-direction: column;
            justify-content: center;
            margin: 10px 8px;
        ">
            <div style="font-size:14px; color:#d8b9ff; font-weight:500;">{label}</div>
            <div style="font-size:18px; color:#f5e9ff; font-weight:600;">{value}</div>
        </div>
        """, unsafe_allow_html=True)


    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Attrition Rate (%)", kpi["Attrition Rate"])
    with col2:
        metric_card("Avg Satisfaction of Leavers", kpi["Avg Satisfaction of Leaver"])
    with col3:
        metric_card("Avg Years At Company (Leavers)", kpi["Avg Years At Company (Leavers)"])


    col4, col5, col6 = st.columns(3)
    with col4:
        metric_card("Avg Monthly Income (Leavers)", kpi["Avg Monthly Income"])
    with col5:
        metric_card("Highest Attrition Dept", kpi["Highest Attrition Department"])
    with col6:
        metric_card("Highest Attrition Role", kpi["Highest Attrition Job Role"])
        
    # ///////////////////         Subtabs                   /////////////////////////////////////////////////////////////////////////////
    attritiontab,insighttab=st.tabs(["Attrition Insight Visualization","Dataset Insights"])
    
    with attritiontab:
        # //////////////            Attrition graphs            ///////////////////////////////////////////////////////////////////////////////
        st.subheader("Attrition Insights Visualizations")
        grp1,grp2=st.columns(2,gap="large")
        with grp1:
            age_bins=[0,30,40,50,100]
            age_labels=["< 30","30-40","40-50","50+"]
            age_demo=pd.cut(df["Age"],bins=age_bins,labels=age_labels,right=False)

            st.markdown("1. Attrition by Age Group")
            fig,ax=plt.subplots(figsize=(5,4))
            sns.countplot(x=age_demo,hue=df["Attrition"],ax=ax,palette="Purples",alpha=0.9)
            st.pyplot(fig)
            
        with grp2:
            income_bins=[0,3000,6000,10000,20000]
            income_labels=['<30','3k-6k','6k-10k','10k+']
            income_demo=pd.cut(df["MonthlyIncome"],bins=income_bins,labels=income_labels,right=False)
            
            st.markdown("2. Attrition by Income Group")
            fig,ax=plt.subplots(figsize=(5,4))
            sns.countplot(x=income_demo,hue=df["Attrition"],palette="Purples",alpha=0.9)
            st.pyplot(fig)
            
        grp3,grp4 =st.columns(2,gap="large")
        with grp3:
            
            short_labels = {
                "Sales Executive": "Sales ",
                "Research Scientist": "Research",
                "Laboratory Technician": "Lab. Tech",
                "Manufacturing Director": "MD",
                "Healthcare Representative": "Healthcare",
                "Manager": "Manager",
                "Sales Representative": "Sales Rep",
                "Research Director": "Res. Dir",
                "Human Resources": "HR"
            }
            st.markdown("3. Attrition by Job Role")
            fig,ax=plt.subplots(figsize=(5,4.4))
            sns.countplot(y="JobRole",hue="Attrition",data=df,ax=ax,palette="Purples",alpha=0.9)
            ax.set_yticklabels(
                [short_labels.get(label.get_text(), label.get_text())
                for label in ax.get_yticklabels()],
            )
            st.pyplot(fig)
        
        with grp4:
            st.markdown("4. Monthly Income vs OverTime (Attrition)")
            fig,ax=plt.subplots(figsize=(5,4))
            sns.violinplot(x="OverTime",y="MonthlyIncome",hue="Attrition",data=df,split=True,ax=ax,palette="Purples",alpha=0.9)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x/1000:.1f}k'))

            st.pyplot(fig)
            
        grp5,grp6=st.columns(2,gap="large")
        with grp5:
            st.markdown("5. Attrition(Yes) by Overtime")
            overtime_attrition=df[df["Attrition"]=="Yes"]["OverTime"].value_counts()
            colors = sns.color_palette("Purples", 2)
            
            fig,ax=plt.subplots(figsize=(5,4))
            ax.pie(overtime_attrition,labels=overtime_attrition.index,autopct="%1.1f%%",startangle=90,colors=colors[:len(overtime_attrition)],explode=[0.05,0])
            ax.legend()
            st.pyplot(fig)
            
        with grp6:
            st.markdown("5. Attrition(No) by Overtime")
            overtime_stayer=df[df["Attrition"]=="No"]["OverTime"].value_counts()
            colors=sns.color_palette("Purples",2)
            fig,ax=plt.subplots(figsize=(5,4))
            ax.pie(overtime_stayer,labels=overtime_stayer.index,autopct="%1.1f%%",startangle=90,colors=colors[:len(overtime_stayer)],explode=[0.05,0])
            ax.legend()
            st.pyplot(fig)
            
        grp7,grp8 =st.columns(2,gap="large")
        with grp7:
            st.markdown("7. Attrition vs Number of Companies Worked")
            fig,ax=plt.subplots(figsize=(5,4))
            sns.countplot(x="NumCompaniesWorked",hue="Attrition",data=df,ax=ax,palette="Purples",alpha=0.9)
            st.pyplot(fig)
            
        with grp8:
            st.markdown("8. Attrition by Job Satisfaction")
            fig, ax = plt.subplots(figsize=(5,4))
            sns.violinplot(x="JobSatisfaction", y="MonthlyIncome", hue="Attrition", split=True, data=df, ax=ax,palette="Purples",alpha=0.9)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x/1000:.1f}k'))
            st.pyplot(fig)
            
            
        grp9,grp10=st.columns(2,gap="large")
        with grp9:
            st.markdown("8. Attrition by Job Satisfaction and Monthly Income")
            fig, ax = plt.subplots(figsize=(5,4))
            sns.stripplot(data=df, x='JobSatisfaction', y='MonthlyIncome', hue='Attrition', dodge=True, ax=ax,palette="Purples",alpha=0.9)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x/1000:.1f}k'))
            st.pyplot(fig)
            
        with grp10:
            st.markdown("10. Attrition(Yes) by Gender")
            gender_attrition=df[df["Attrition"]=="Yes"]["Gender"].value_counts()
            colors=sns.color_palette("Purples",2)
            fig,ax=plt.subplots(figsize=(5,4))
            ax.pie(gender_attrition,labels=gender_attrition.index,autopct="%1.1f%%",startangle=90,colors=colors[:len(gender_attrition)],explode=[0.05,0])
            ax.legend(loc="upper left")
            st.pyplot(fig)
            
    with insighttab:
        st.subheader("Dataset Insights")
        st.markdown(f"◉ **Dataset Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns")
        st.write("◉ **Column types:**")
        st.write(df.dtypes.value_counts())
        st.write("◉ **Missing Values:**")
        st.write(df.isnull().sum().sort_values(ascending=False).head(5))
        
        st.markdown("Target Variable Distribution (Attrition)")
        colors = sns.color_palette("Purples", 2)
        fig,ax=plt.subplots(figsize=(5,4))
        attrition=df["Attrition"].value_counts()
        ax.pie(attrition,labels=attrition.index,autopct="%1.1f%%",startangle=90,colors=colors[:len(attrition)],explode=[0.05,0])
        ax.legend()
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.pyplot(fig,use_container_width=True)

        categorical_cols=df.select_dtypes(include=["object","category"]).columns.tolist()
        ordinal_cols=["Education","EnvironmentSatisfaction","JobInvolvement","JobLevel","JobSatisfaction","PerformanceRating","RelationshipSatisfaction","StockOptionLevel","WorkLifeBalance"]
        numeric_cols=df.select_dtypes(include=["int64","float64"]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col not in ordinal_cols]
        
        st.markdown("Explore Numeric Features")
        selected_num=st.selectbox("Choose a numeric column:", numeric_cols)
        fig,ax=plt.subplots(figsize=(6,4))
        sns.histplot(df[selected_num],kde=True,ax=ax,palette="Purples",color=colors[1])
        ax.set_title(f"Distribution of {selected_num}")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.pyplot(fig,use_container_width=True)
            
        st.markdown("Explore Categorical Features")
        selected_cat=st.selectbox("Choose a Categorical column:",categorical_cols)
        sns.countplot(x=selected_cat,data=df,palette="Purples",ax=ax)
        ax.set_title(f"Distribution of {selected_cat}")
        ax.tick_params(axis='x',rotation=45)
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.pyplot(fig,use_container_width=True)
            
        st.markdown("Explore Ordinal Features")
        selected_ordinal=st.selectbox("Choose an Ordinal Feature",ordinal_cols)
        fig,ax=plt.subplots(figsize=(6,4))
        order=sorted(df[selected_ordinal].unique())
        sns.countplot(x=selected_ordinal,data=df,order=order,palette="Purples",ax=ax)
        ax.set_title(f"Distribution of {selected_ordinal}")
        col1, col2, col3 = st.columns([1, 2, 1]) 
        with col2:
            st.pyplot(fig,use_container_width=True)
        
        st.markdown("Correlation Heatmap(Numeric Features)")
        fig, ax = plt.subplots(figsize=(10,6))
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=False, cmap="Purples", ax=ax)
        st.pyplot(fig)
        
        st.markdown("◉ **Summary Statistics**")
        st.dataframe(df.describe().T)
        
with tab2:
    st.subheader("Employee Attrition Prediction and Training Insights")
    st.markdown("Fill the details below to predict the likelihood of attrition:")
    col1,col2=st.columns(2)
    with col1:
        OverTime = st.selectbox("OverTime (Yes/No)", ["Yes", "No"])
        TotalWorkingYears = st.number_input("TotalWorkingYears", min_value=0, max_value=40, step=1)
        BusinessTravel_Freq = st.selectbox("BusinessTravel_Travel_Frequently", [True, False])
        NumCompaniesWorked = st.number_input("NumCompaniesWorked", min_value=0, max_value=20, step=1)
        JobLevel = st.selectbox("JobLevel", [1, 2, 3, 4, 5])
        EnvironmentSatisfaction = st.selectbox("EnvironmentSatisfaction", [1, 2, 3, 4])
        StockOptionLevel = st.selectbox("StockOptionLevel", [0, 1, 2, 3])
        Age = st.number_input("Age", min_value=18, max_value=65, step=1)

    with col2:
        BusinessTravel_Rarely = st.selectbox("BusinessTravel_Travel_Rarely", [True, False])
        JobRole_LabTech = st.selectbox("JobRole: Laboratory Technician", [True, False])
        DistanceFromHome = st.number_input("DistanceFromHome", min_value=0, max_value=50, step=1)
        YearsSinceLastPromotion = st.number_input("YearsSinceLastPromotion", min_value=0, max_value=20, step=1)
        MaritalStatus = st.selectbox("MaritalStatus_Single", [True, False])
        JobSatisfaction = st.selectbox("JobSatisfaction", [1, 2, 3, 4])
        MonthlyIncome = st.number_input("MonthlyIncome", min_value=1000, max_value=50000, step=500)


    user_data = pd.DataFrame([{
        "OverTime_Yes": True if OverTime == "Yes" else False,
        "TotalWorkingYears": TotalWorkingYears,
        "BusinessTravel_Travel_Frequently": BusinessTravel_Freq,
        "NumCompaniesWorked": NumCompaniesWorked,
        "JobLevel": JobLevel,
        "BusinessTravel_Travel_Rarely": BusinessTravel_Rarely,
        "EnvironmentSatisfaction": EnvironmentSatisfaction,
        "JobRole_Laboratory Technician": JobRole_LabTech,
        "DistanceFromHome": DistanceFromHome,
        "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "MaritalStatus_Single": MaritalStatus,
        "JobSatisfaction": JobSatisfaction,
        "StockOptionLevel": StockOptionLevel,
        "MonthlyIncome": MonthlyIncome,
        "Age": Age
    }])
    
    if st.button("Predict Attrition"):
        prediction = model_pipeline.predict(user_data)[0]
        prob = model_pipeline.predict_proba(user_data)[0][1]*100

        st.subheader("Prediction Result")
        st.write(f"**Prediction:** {'Attrition' if prediction==1 else 'No Attrition'}")
        st.write(f"**Probability of Attrition:** {prob:.2f}%")


        st.subheader("SHAP Explanation for This Prediction")
        explainer = shap.Explainer(model_pipeline.named_steps["classifier"])
        shap_values = explainer(user_data)
        col1, col2, col3 = st.columns([1, 2, 1]) 
        with col2:
            fig, ax = plt.subplots(figsize=(6,5))
            shap.plots.waterfall(shap_values[0], show=False)
            st.pyplot(fig)

        
    subtab1,subtab2,subtab3=st.tabs(["Feature Importance (All)","Selected Feature Importance (XGBoost)","Metrics"])
    with subtab1:
        st.subheader("SHAP Feature Importance (All)")
        shap_table=pd.read_csv("model_resources/shap_values_feature_selection.csv",index_col=False)
        st.dataframe(shap_table.head(20),height=300,hide_index=True)
        
        col1, col2, col3 = st.columns([1, 2, 1]) 
        with col2:
            st.image("model_resources/shap_barplot_filtered.png",caption="Top Feature Bar Plot")
            st.image("model_resources/shap_summary_plot.png",caption="SHAP Summary Plot")
        
    with subtab2:
        st.subheader("XGBoost Feature Importance")
        xgb_importance=pd.read_csv("model_resources/xgb_shap_importance.csv",index_col=False)
        st.dataframe(xgb_importance,height=300,hide_index=True)
        
        col1, col2, col3 = st.columns([1, 2, 1]) 
        with col2:
            st.image("model_resources/xgb_shap_bar_top15.png",caption="Top 15 XGBoost Features",)
            st.image("model_resources/xgb_summary_plot.png", caption="XGBoost SHAP Summary Plot")
        
    with subtab3:
        st.subheader("Model Performance Metrics")
        
        metrics_df=pd.read_csv("model_resources/xgboost_metrics.csv")
        st.dataframe(metrics_df.T)
    st.info("""
    ### 🔎 How to read SHAP colors:
    - **Red bars** → The feature **increases** the prediction (pushes towards higher risk / class 1).
    - **Blue bars** → The feature **decreases** the prediction (pushes towards lower risk / class 0).
    - The **length of the bar** shows how strong the feature’s impact is.
    - The **base value** (grey dot at the bottom) is the average model prediction, and the waterfall shows how each feature shifts the prediction from this baseline.
    """)