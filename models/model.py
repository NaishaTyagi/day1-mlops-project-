import pandas as pd 
from sklearn.linear_model import LinearRegression 
import joblib 

data = pd.read_csv('../data/houseData.csv')
X = data[['area']]
Y = data['price']


model = LinearRegression()
model.fit(X,Y)

joblib.dump(model, 'model.pkl')
print("model trained, saved as model.pkl3 added to github repos" \
"")