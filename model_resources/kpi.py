
def calculate_kpi(df):
    total_employees=len(df)
    attrition_rate=(df["Attrition"].value_counts().get("Yes",0)/total_employees)*100
    avg_staisfaction_leavers=df[df['Attrition']=="Yes"]["JobSatisfaction"].mean()
    avg_years_company=df[df["Attrition"]=="Yes"]["YearsAtCompany"].mean()
    avg_monthly_income=df[df["Attrition"]=="Yes"]["MonthlyIncome"].mean()
    highest_attrition_dept=df[df["Attrition"]=="Yes"]["Department"].mode()[0]
    highest_attrition_role=df[df["Attrition"]=="Yes"]["JobRole"].mode()[0]
    
    return {
        "Attrition Rate":round(attrition_rate,2),
        "Avg Satisfaction of Leaver": round(avg_staisfaction_leavers,2),
        "Avg Years At Company (Leavers)" : round(avg_years_company,2),
        "Avg Monthly Income":round(avg_monthly_income,2),
        "Highest Attrition Department": highest_attrition_dept,
        "Highest Attrition Job Role":highest_attrition_role
    }