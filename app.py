import streamlit as st
import pandas as pd
import numpy as np
import sqlite3, hashlib, secrets, os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(page_title='EstateIQ',layout='wide')
C=['location','property_type','furnishing']; N=['area','bedrooms','bathrooms','age','parking']; F=C+N
@st.cache_data
def data():
 if os.path.exists('properties.csv'): return pd.read_csv('properties.csv').drop_duplicates().dropna(subset=['price'])
 r=np.random.default_rng(42); n=2500
 d=pd.DataFrame({'location':r.choice(['Noida','Greater Noida','Ghaziabad'],n),'property_type':r.choice(['Apartment','Villa'],n),'furnishing':r.choice(['Unfurnished','Semi-furnished','Furnished'],n),'area':r.integers(500,3500,n),'bedrooms':r.integers(1,5,n),'bathrooms':r.integers(1,4,n),'age':r.integers(0,25,n),'parking':r.integers(0,2,n)})
 d['price']=(d.area*d.location.map({'Noida':8500,'Greater Noida':6000,'Ghaziabad':5000})+d.bedrooms*180000+d.bathrooms*90000-d.age*45000+d.parking*250000+(d.property_type=='Villa')*800000+r.normal(0,400000,n)).clip(500000)/100000
 return d
@st.cache_resource
def train(d):
 x,t,y,v=train_test_split(d[F],d.price,test_size=.2,random_state=42)
 def prep(): return ColumnTransformer([('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),C),('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),N)])
 models={'DNN':MLPRegressor(hidden_layer_sizes=(128,64,32),activation='relu',solver='adam',early_stopping=True,max_iter=350,random_state=42),'Linear regression':LinearRegression(),'Random forest':RandomForestRegressor(n_estimators=80,random_state=42),'Gradient boosting':GradientBoostingRegressor(random_state=42)}
 rows=[]; fitted={}
 for name,m in models.items():
  p=make_pipeline(prep(),m); p.fit(x,y); pred=p.predict(t); fitted[name]=p; rows.append([name,mean_absolute_error(v,pred),mean_squared_error(v,pred),mean_squared_error(v,pred)**.5,r2_score(v,pred)])
 return fitted['DNN'],pd.DataFrame(rows,columns=['Model','MAE','MSE','RMSE','R²']),pd.DataFrame({'Actual':v.to_numpy(),'Predicted':fitted['DNN'].predict(t)})
d=data(); model,metrics,comparison=train(d)
con=sqlite3.connect('estate.db'); con.execute('CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, password TEXT, role TEXT)'); con.execute('CREATE TABLE IF NOT EXISTS listings (id INTEGER PRIMARY KEY, owner TEXT, location TEXT, property_type TEXT, furnishing TEXT, area REAL, bedrooms INTEGER, bathrooms INTEGER, age INTEGER, parking INTEGER, price REAL)'); con.execute('CREATE TABLE IF NOT EXISTS saves (user TEXT, listing INTEGER, UNIQUE(user,listing))'); con.commit()
def digest(p,s): return hashlib.pbkdf2_hmac('sha256',p.encode(),bytes.fromhex(s),200000).hex()
st.title('EstateIQ | Real Estate Intelligence'); st.caption('Prices in INR lakh. '+('User-supplied dataset; verify provenance and units.' if os.path.exists('properties.csv') else 'DEMO ONLY — synthetic training data, not real market valuations.'))
with st.sidebar:
 if 'user' not in st.session_state:
  name=st.text_input('Username'); pw=st.text_input('Password',type='password'); a,b=st.columns(2)
  if a.button('Register'):
   if not name.strip() or len(pw)<8: st.error('Enter a username and password of at least 8 characters.')
   else:
    salt=secrets.token_hex(16)
    try: con.execute('INSERT INTO users VALUES (?,?,?)',(name,salt+':'+digest(pw,salt),'user')); con.commit(); st.success('Registered. Log in.')
    except sqlite3.IntegrityError: st.error('Username exists')
  if b.button('Login'):
   row=con.execute('SELECT password,role FROM users WHERE name=?',(name,)).fetchone()
   if row and secrets.compare_digest(digest(pw,row[0].split(':')[0]),row[0].split(':')[1]): st.session_state.user=name; st.session_state.role=row[1]; st.rerun()
   else: st.error('Invalid credentials')
 else:
  st.write(st.session_state.user)
  if st.button('Logout'): st.session_state.clear(); st.rerun()
 page=st.radio('Navigate',['Search & recommendations','Price prediction','My listings','Wishlist','Analytics','Admin'])
user=st.session_state.get('user'); listings=pd.read_sql_query('SELECT * FROM listings',con)
def fields(prefix,default=None):
 default=default or {}; out={}
 for c in C:
  opts=sorted(d[c].dropna().unique().tolist()); out[c]=st.selectbox(c.replace('_',' ').title(),opts,index=opts.index(default[c]) if default.get(c) in opts else 0,key=prefix+c)
 for c in N:
  lo=1 if c in ['area','bedrooms','bathrooms'] else 0; out[c]=st.number_input(c.title(),min_value=lo,value=int(default.get(c,1000 if c=='area' else max(lo,2 if c in ['bedrooms','bathrooms'] else 0))),key=prefix+c)
 return out
def predict(x): return max(0,float(model.predict(pd.DataFrame([x])[F])[0]))
if page=='Price prediction':
 x=fields('pred'); st.metric('Estimated price',f'₹{predict(x):,.2f} lakh')
elif page=='My listings':
 if not user: st.info('Log in to manage listings.')
 else:
  mine=listings[listings.owner==user]; st.dataframe(mine); choice=st.selectbox('Listing',['New']+mine.id.tolist()); old={} if choice=='New' else mine[mine.id==choice].iloc[0].to_dict(); x=fields('edit'+str(choice),old); st.metric('AI estimate',f'₹{predict(x):.2f} lakh'); price=st.number_input('Asking price (lakh)',min_value=0.1,value=float(old.get('price',50)))
  if st.button('Save listing'):
   vals=[x[c] for c in F]+[price]
   if choice=='New': con.execute('INSERT INTO listings (owner,'+','.join(F)+',price) VALUES ('+','.join(['?']*9)+')',[user]+vals)
   else: con.execute('UPDATE listings SET '+','.join(c+'=?' for c in F+['price'])+' WHERE id=? AND owner=?',vals+[int(choice),user])
   con.commit(); st.rerun()
  if choice!='New' and st.button('Delete listing'): con.execute('DELETE FROM listings WHERE id=? AND owner=?',(int(choice),user)); con.execute('DELETE FROM saves WHERE listing=?',(int(choice),)); con.commit(); st.rerun()
elif page=='Search & recommendations':
 x=fields('search'); budget=st.number_input('Maximum budget (lakh)',min_value=1,value=150); strict=st.checkbox('Only preferred location'); pool=listings[listings.price<=budget].copy()
 if strict: pool=pool[pool.location==x['location']]
 if pool.empty: st.info('No matching listings. Register and add a property, or use the demo catalogue.'); pool=d[d.price<=budget].head(100).copy(); pool=pool[pool.location==x['location']] if strict else pool; pool['id']=-1
 if not pool.empty:
  transform=model.steps[0][1]; pool['match']=cosine_similarity(transform.transform(pd.DataFrame([x])[F]),transform.transform(pool[F]))[0]; pool['estimate']=model.predict(pool[F]); pool['asking_minus_estimate']=pool.price-pool.estimate
  for _,p in pool.sort_values('match',ascending=False).head(10).iterrows():
   st.write(f"**{p.property_type} · {p.location}** — {p.area} sqft · {p.bedrooms} BHK | ₹{p.price:.2f} lakh | estimate ₹{p.estimate:.2f} lakh | difference ₹{p.asking_minus_estimate:.2f} lakh")
   if user and p.id!=-1 and st.button('Save property',key='save'+str(p.id)): con.execute('INSERT OR IGNORE INTO saves VALUES (?,?)',(user,int(p.id))); con.commit(); st.success('Saved')
elif page=='Wishlist':
 if user: st.dataframe(pd.read_sql_query('SELECT listings.* FROM listings JOIN saves ON listings.id=saves.listing WHERE saves.user=?',con,params=[user]))
 else: st.info('Log in first.')
elif page=='Analytics':
 st.dataframe(metrics); st.bar_chart(d.groupby('location').price.mean()); st.bar_chart(d.price.value_counts(bins=12).sort_index().rename_axis('Price band').reset_index(name='Count').assign(**{'Price band':lambda x:x['Price band'].astype(str)}).set_index('Price band')); st.scatter_chart(comparison,x='Actual',y='Predicted')
else:
 if st.session_state.get('role')!='admin': st.warning('Administrator access required.')
 else:
  st.dataframe(pd.read_sql_query('SELECT name,role FROM users',con)); st.dataframe(listings); target=st.number_input('Listing ID to remove',min_value=1,step=1)
  if st.button('Remove listing'): con.execute('DELETE FROM listings WHERE id=?',(target,)); con.execute('DELETE FROM saves WHERE listing=?',(target,)); con.commit(); st.rerun()
con.close()
