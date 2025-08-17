from statistics import mean
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler,LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split,LeaveOneOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import psycopg2,os
import seaborn as sns
from sklearn.metrics import confusion_matrix
from joblib import dump,load
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
from flask import Flask, render_template

os.environ["LOKY_MAX_CPU_COUNT"] = "2"
app = Flask(__name__,template_folder=os.path.abspath("templates"))


opportunities_path = './opportunites.csv'
opportunities_failed_path = './init_failed.csv'
opportunities_normalized_path = './opportunites_normalized.csv'
rating_file_path = './rating.csv'
scaler = MinMaxScaler()

# Connect to your postgres DB
conn = psycopg2.connect(database="empire", user="epuzzle_api_development", password="dMCgEonVijn7wIu", host="epuzzle-psql-database-development.internal", port=5432)

# Open a cursor to perform database operations
cur = conn.cursor()


def query_from_DB(query):

    # Execute a query
    cur.execute(query)

    # Retrieve query results
    records = cur.fetchall()
    
    return records

# columns_to_normalize = {
#     'risk_level': lambda x: 5 - x,  # Inverter risco
#     'market_value': lambda x: x,  # Manter valor de mercado como está
#     'income_from_sale': lambda x: x,  # Manter a receita como está
#     'distribution_commission': lambda x: -x,  # Inverter custos
#     'sale_commission': lambda x: x,  # Inverter custos
#     'investment_duration_months': lambda x: 24 - x,  # Preferir prazos curtos
#     'building_year': lambda x: x  # Manter ano de construção
# }


columns_to_normalize = {
    'risk_level': lambda x: 5 - x,  # Inverter risco (níveis mais baixos são melhores)
    'distribution_commission': lambda x: -x,
    'sale_commission': lambda x: -x,  
    'acquisition_commissions': lambda x: -x,  
    'taxes': lambda x: -x,  
    'licensing_fees': lambda x: -x,  
    'other_management_costs': lambda x: -x,  
    'other_financial_costs': lambda x: -x,  
    'development_taxes': lambda x: -x,  
    'promotion_costs': lambda x: -x,  
    'formalities': lambda x: -x,  
    'investment_duration_months': lambda x: 24 - x,
    'market_value': lambda x: x,
    'income_from_sale': lambda x: x,
    'project_yield': lambda x: x / 100,  # Se for percentagem, converte para [0,1]
}



# scaling_columns = ["asking_price","total_investment","risk_level","distribution_commission","acquisition_commissions","sale_commission","taxes","licensing_fees","other_management_costs","other_financial_costs","rents","promoter_benefit","development_taxes","income_from_sale","promotion_costs","market_value","deed_value","formalities",'deed_proportion','taxes_proportion', 'formalities_proportion','acquisition_commissions_proportion','distribution_commission_proportion','licensing_fees_proportion','promotion_costs_proportion','other_financial_costs_proportion','net_revenue_distribuiton','project_yield']

scaling_columns = ["asking_price","total_investment","risk_level","distribution_commission","acquisition_commissions","sale_commission","taxes","licensing_fees","other_management_costs","other_financial_costs","rents","promoter_benefit","development_taxes","income_from_sale","promotion_costs","market_value","deed_value","formalities",'deed_proportion','taxes_proportion', 'formalities_proportion','acquisition_commissions_proportion','distribution_commission_proportion','licensing_fees_proportion','promotion_costs_proportion','other_financial_costs_proportion','net_revenue_distribuiton','project_yield']


def RandomForest_Report(x_test,y_train,y_test,y_pred,report,accuracy,prob_accept,prob_reject,predicted_class,arrayMostEqual,TITLE_REPORT):

    print(TITLE_REPORT)
    print(f"📌 ACCURACY: {accuracy:.4f}\n")

    conf_matrix(y_test,y_pred)

    print("📋CLASSIFICATION REPORT:")
    report_df = pd.DataFrame(report).transpose()
    print(report_df, "\n")

    print("TRAIN DISTRIBUITON:")
    print(np.bincount(y_train))
    print("TEST DISTRIBUITON:")
    print(np.bincount(y_test)) 

    print(f"🔮 NEW OPPORTUNITIE PREDICT")
    print(f"✅ PROB. BEING ACCEPTED: {prob_accept:.2f}")
    print(f"❌ PROB. BEING REJECTED: {prob_reject:.2f}")
    print(f"🟢 **FINAL RESULT:** {predicted_class}\n")

    print("📋 5 MOST SIMILAR OPPORTUNITIES:")
    print(arrayMostEqual)


def log_write(content):

    f = open("log.txt","w")
    f.write(content)

def conf_matrix(y_test,y_pred):

    conf_mat = confusion_matrix(y_test,y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues", xticklabels=["Rejected", "Accepted"], yticklabels=["Rejected", "Accepted"])
    plt.xlabel("Predict")
    plt.ylabel("Real")
    plt.title("Confusion Matrix")
    plt.show()

def variables_weight(model,similarity_matrix):
    # Visualizar a importância das variáveis
    feature_importances = model.feature_importances_

    # Plotar gráfico de barras
    plt.figure(figsize=(8, 6))
    sns.barplot(x=np.arange(len(feature_importances)), y=feature_importances)
    plt.title("Importância das Variáveis")
    plt.ylabel("Importância")
    plt.show()

def GradientBoosting(similarity_matrix,data):

    X_train = similarity_matrix[:-1]

    Y_train = data["accepted"]  # Apenas os status das oportunidades passadas

    
    x_train, x_test, y_train, y_test = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

    # Treinar o modelo Random Forest
    model = GradientBoostingClassifier(n_estimators=500, learning_rate=0.1)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    report = classification_report(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test,y_pred,output_dict=True)
    
    # Prever a nova oportunidade
    # new_opportunity = np.array(new_opportunity).reshape(1, -1)
    new_opportunity = similarity_matrix[-1].reshape(1, -1)
    # prediction = model.predict(new_opportunity.reshape(1, -1))

    probabilities = model.predict_proba(new_opportunity)
    prob_accept = probabilities[0][1]  # Probabilidade de ser aceite
    prob_reject = probabilities[0][0]  # Probabilidade de ser rejeitado
    predicted_class = "Accepted" if prob_accept > prob_reject else "Rejected"

    RandomForest_Report(y_train,y_test,y_pred,report,accuracy,prob_accept,prob_reject,predicted_class,model,similarity_matrix,"🔍 RELATÓRIO DE TESTES - GRADIENT BOOSTING MACHINES\n")

    return 1 if prob_accept > prob_reject else 0

def loo_RandomForest(similarity_matrix, data):
    X = similarity_matrix[:-1]  # Todas as linhas menos a última (nova oportunidade)
    y = data["accepted"]        # Status das oportunidades passadas

    loo = LeaveOneOut()  
    model = RandomForestClassifier(random_state=42)  

    y_true,y_pred,accuracies = [],[],[]  # Lista para armazenar os resultados

    for train_index, test_index in loo.split(X):
        x_train, x_test = X[train_index], X[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model.fit(x_train,y_train)
        pred = model.predict(x_test)

        y_true.append(y_test.iloc[0])
        y_pred.append(pred[0])
        accuracies.append(accuracy_score([y_test.iloc[0]], pred))

    mean_accuracy = sum(accuracies) / len(accuracies)  
    report = classification_report(y_true,y_pred,output_dict=True)
    new_opportunity = similarity_matrix[-1].reshape(1, -1)

    probabilities = model.predict_proba(new_opportunity)
    prob_accept = probabilities[0][1]  # Probabilidade de ser aceite
    prob_reject = probabilities[0][0]  # Probabilidade de ser rejeitado
    predicted_class = "Accepted" if prob_accept > prob_reject else "Rejected"

    arrayMostEqual = listMostEqual(similarity_matrix,data)
    RandomForest_Report(x_test,y_train,y_true,y_pred,report,mean_accuracy,prob_accept,prob_reject,predicted_class,arrayMostEqual,"🔍 RELATÓRIO DE TESTES - RANDOM FOREST COM LEAVE-ONE-OUT\n")

    dump(model,'modelRandomForest.joblib')

    return predicted_class,arrayMostEqual,prob_accept,prob_reject

def RandomForest(similarity_matrix,data):

    X = similarity_matrix[:-1]
    y = data["accepted"]  # Apenas os status das oportunidades passadas


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    oversample = SMOTE(sampling_strategy='auto',random_state=42)
    over_X_train, over_y_train = oversample.fit_resample(X_train, y_train)
    
    # Treinar o modelo Random Forest
    model = RandomForestClassifier(class_weight='balanced',random_state=42)
    # model.fit(X_train, y_train)
    model.fit(over_X_train, over_y_train)

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test,y_pred,output_dict=True)
    
    # Prever a nova oportunidade
    # new_opportunity = np.array(new_opportunity).reshape(1, -1)
    new_opportunity = similarity_matrix[-1].reshape(1, -1)
    # prediction = model.predict(new_opportunity.reshape(1, -1))

    probabilities = model.predict_proba(new_opportunity)
    prob_accept = probabilities[0][1]  # Probabilidade de ser aceite
    prob_reject = probabilities[0][0]  # Probabilidade de ser rejeitado
    predicted_class = "ACCEPTED" if prob_accept > prob_reject else "REJECTED"

    arrayMostEqual = listMostEqual(similarity_matrix,data)

    RandomForest_Report(X_test,y_train,y_test,y_pred,report,accuracy,prob_accept,prob_reject,predicted_class,arrayMostEqual,"🔍 TESTS REPORT - SIMPLE RANDOM FOREST\n")

    return predicted_class,arrayMostEqual,prob_accept,prob_reject

def listMostEqual(similarity,data):

    similarity = similarity[-1][:-1] 
    top_n_indices = np.argsort(similarity)[::-1][:5]  # Pegamos os 5 mais parecidos

    return data.iloc[top_n_indices][["name"]]

def recommend_opportunity(input_opportunitie,data):

    dataset = pd.concat([data,input_opportunitie],ignore_index=True)
    
    dataset = dataset.drop(['opportunities_id','name','fractions','property_category','market_segment','address_country','management_fee','accepted',],axis=1)

    similarity_matrix = cosine_similarity(dataset)

    predicted_class,arrayMostEqual,prob_accept,prob_reject = RandomForest(similarity_matrix,data)
    

    # predicted_class,arrayMostEqual,prob_accept,prob_reject = loo_RandomForest(similarity_matrix,data)
    
    # result = GradientBoosting(similarity_matrix,data)
    

    return predicted_class,arrayMostEqual,prob_accept,prob_reject

def normalize_data(data):

    # Aplicar as transformações
    for col, transform in columns_to_normalize.items():
        if col in data:
            data[col] = data[col].apply(transform)

    data[scaling_columns] = scaler.fit_transform(data[scaling_columns])

    return data


def calculate_rating(row):
    # Pesos para cada fator na fórmula de rating
    risk_weight = 0.25
    net_revenue_distribuiton_weight = 0.15
    project_weight = 0.30
    year_weight = 0.15
    duration_weight = 0.15
    
    # Calcular scores com valores normalizados
    risk_score = float(row['risk_level']) * risk_weight
    income_score = (float(row['net_revenue_distribuiton'])) * net_revenue_distribuiton_weight
    cost_score = float(row['project_yield']) * project_weight
    duration_score = float(row['investment_duration_months']) * duration_weight
    year_score = float(row['building_year']) * year_weight

    # Rating final: soma dos scores, limitado entre 0 e 1
    rating = max(0, min(1, risk_score + income_score + cost_score + duration_score + year_score))
    
    return rating


def data_vars_prepare(data):

    data["id"] = data.index + 1
    
    investment_columns = ['deed_value','taxes', 'formalities','acquisition_commissions','distribution_commission','licensing_fees','promotion_costs','other_financial_costs'] 
    
    # investment_porportions = ['deed_proportion','taxes_proportion', 'formalities_proportion','acquisition_commissions_proportion','distribution_commission_proportion','licensing_fees_proportion','promotion_costs_proportion','other_financial_costs_proportion'] 
        
    # depts_columns = ['rent','sale_commission','investment_amortization','income_from_sale', 'sale_commission','promoter_benefit','development_taxes','other_management_costs','project_management'] 

    data['total_investment'] = data[investment_columns].astype(float).sum(axis=1)

    data['deed_proportion'] = (data['deed_value'].astype(float)/data['total_investment'])*100
    data['taxes_proportion'] = (data['taxes'].astype(float)/data['total_investment'])*100
    data['formalities_proportion'] = (data['formalities'].astype(float)/data['total_investment'])*100
    data['acquisition_commissions_proportion'] = (data['acquisition_commissions'].astype(float)/data['total_investment'])*100
    data['distribution_commission_proportion'] = (data['distribution_commission'].astype(float)/data['total_investment'])*100
    data['licensing_fees_proportion'] = (data['licensing_fees'].astype(float)/data['total_investment'])*100
    data['promotion_costs_proportion'] = (data['promotion_costs'].astype(float)/data['total_investment'])*100
    data['other_financial_costs_proportion'] = (data['other_financial_costs'].astype(float)/data['total_investment'])*100

    if(str(data['management_fee']) in '2018'):
        data['net_revenue_distribuiton'] = 0.1*((data['income_from_sale'].astype(float)+data['rents'].astype(float))-(data['sale_commission'].astype(float)-data['total_investment'].astype(float)-data['promoter_benefit'].astype(float)-data['development_taxes'].astype(float)-data['other_management_costs'].astype(float)-data['promoter_benefit'].astype(float)))
    else:
        data['net_revenue_distribuiton'] = 0.123*((data['income_from_sale'].astype(float)+data['rents'].astype(float))-(data['sale_commission'].astype(float)-data['total_investment'].astype(float)-data['promoter_benefit'].astype(float)-data['development_taxes'].astype(float)-data['other_management_costs'].astype(float)-data['promoter_benefit'].astype(float)))

    data['project_yield'] = round((data['net_revenue_distribuiton']/data['total_investment'])*100,2)
    
    data = data.fillna(0)

    data['rating'] = (data.apply(calculate_rating, axis=1)*5).round(1)

    # Criar a coluna 'Accepted': 1 se status NÃO for 'Archived', 0 caso contrário
    data["accepted"] = data["status"].apply(lambda x: 0 if x == "ARCHIVED" else 1)

    data = data.drop(['status'],axis=1)

    return data


def init_data():

    oportunities_accepted = query_from_DB("SELECT o.id,o.name,o.address_country,o.risk_level,o.fractions,o.building_year,o.property_category,o.market_segment,o.investment_duration_months,o.market_value,o.asking_price,o.deed_value,o.taxes,o.formalities,o.development_taxes,o.acquisition_commissions,o.distribution_commission,o.licensing_fees,o.promotion_costs,o.other_management_costs,o.income_from_sale,o.other_financial_costs,o.rents,o.promoter_benefit,o.sale_commission,o.management_fee,o.status FROM opportunities o")
    
    data = pd.DataFrame(oportunities_accepted,columns=["opportunities_id","name","address_country","risk_level","fractions","building_year","property_category","market_segment","investment_duration_months","market_value","asking_price","deed_value","taxes","formalities","development_taxes","acquisition_commissions","distribution_commission","licensing_fees","promotion_costs","other_management_costs","income_from_sale","other_financial_costs","rents","promoter_benefit","sale_commission","management_fee","status"])
    
    failed_data = pd.read_csv(opportunities_failed_path).drop(['investment_value','yield','motivo'],axis=1)

    data = pd.concat([data,failed_data],ignore_index=True)
    
    dataset = data_vars_prepare(data)

    data_normalized = normalize_data(dataset)

    return data_normalized


def input_opp():

    input = query_from_DB("SELECT o.id,o.name,o.address_country,o.risk_level,o.fractions,o.building_year,o.property_category,o.market_segment,o.investment_duration_months,o.market_value,o.asking_price,o.deed_value,o.taxes,o.formalities,o.development_taxes,o.acquisition_commissions,o.distribution_commission,o.licensing_fees,o.promotion_costs,o.other_management_costs,o.income_from_sale,o.other_financial_costs,o.rents,o.promoter_benefit,o.sale_commission,o.management_fee,o.status FROM opportunities o where o.id ='e925a82a-57c1-11ea-94cb-005056010568' ")

    input_data = pd.DataFrame(input,columns=["opportunities_id","name","address_country","risk_level","fractions","building_year","property_category","market_segment","investment_duration_months","market_value","asking_price","deed_value","taxes","formalities","development_taxes","acquisition_commissions","distribution_commission","licensing_fees","promotion_costs","other_management_costs","income_from_sale","other_financial_costs","rents","promoter_benefit","sale_commission","management_fee","status"])


    return input_data


# @app.route("/")
def main ():

    if(os.path.isfile(opportunities_normalized_path)):
        #File exists, load do file 
        dataset = pd.read_csv(opportunities_normalized_path)
    else:
        dataset = init_data()
        dataset.to_csv(opportunities_normalized_path,index=False)


    new_opportunitie = input_opp()

    new_opportunitie = data_vars_prepare(new_opportunitie)

    new_opportunitie_normalized = normalize_data(new_opportunitie)

    new_opportunitie_normalized.to_csv("o.csv")
    predicted_class,arrayMostEqual,prob_accept,prob_reject = recommend_opportunity(new_opportunitie_normalized,dataset)
    
    arrayMostEqual = arrayMostEqual.to_dict(orient="records")

    # return render_template('index.html',prob_accept = prob_accept,prob_reject = prob_reject,arrayMostEqual=arrayMostEqual)

if __name__ == "__main__":
    # app.run(debug=True, extra_files=[os.path.join("templates", f) for f in os.listdir("templates")])
    main()