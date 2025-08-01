import streamlit as st 
import pandas as pd 
import pickle 
from sklearn.metrics.pairwise import cosine_similarity  

with open('model.pkl','rb') as file:
    model=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)
data=pd.read_csv('sp500_companies.csv')
features=['Marketcap','Ebitda','Revenuegrowth']
data = data.dropna(subset=features).reset_index(drop=True)


st.title('Get Your Stocks')
st.write('We will give you recommendations based on the fundamental of the stocks. we will recommend you stocks which are fundamentally similar')
st.write('Enter the stock name you want to search for')

option =st.selectbox(
    'Select a stock',
    data['Shortname'].values.tolist()
)


def recommend_stocks(input_stock,data,scaler,top_n=5):
    features=['Marketcap','Ebitda','Revenuegrowth']
    data = data.dropna(subset=features).reset_index(drop=True)

    if input_stock not in data['Shortname'].values:
        raise ValueError('Stock not found in the dataset.')
        
    X_scaled=scaler.transform(data[features])
    input_idx=data[data['Shortname']==input_stock].index[0]
    input_vec=X_scaled[input_idx].reshape(1, -1)
    similarity_scores=cosine_similarity(input_vec,X_scaled)[0]
    similarity_indices=similarity_scores.argsort()[::-1]
    similarity_indices=[i for i in similarity_indices if i!=input_idx][:top_n]
    result=data.iloc[similarity_indices].copy()
    result['SimilarityScore']=similarity_scores[similarity_indices]
    return result[['Shortname','Marketcap','Ebitda','Revenuegrowth']]

if st.button('Get Recommendations'):
    if option:
        recommendations = recommend_stocks(option,data,scaler)
        st.write(f'Recommendations for {option}')
        st.dataframe(recommendations)
    else:
        st.write('Please select a stock to get recommendations.')   

