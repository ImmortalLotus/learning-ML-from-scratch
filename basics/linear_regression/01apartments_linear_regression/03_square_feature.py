
raw_data = [
    (50,  2, "downtown",   385),
    (65,  5, "suburb",     352),
    (70, 12, "industrial", 304),
    (55, 25, "downtown",   340),
    (80, 30, "suburb",     362),
    (60, 35, "industrial", 240),
    (75, 45, "downtown",   435),
    (50, 55, "suburb",     292),
    (85, 65, "industrial", 435),
    (60, 75, "downtown",   525),
    (70, 80, "suburb",     518),
    (90, 10, "downtown",   510),
]
n=len(raw_data)
learning_rate=0.1
max_epochs=10000

categories=sorted(set(row[2] for row in raw_data))

pivoted = [
    (meters, age, *(int(neighborhood == cat) for cat in categories), price)
    for meters, age, neighborhood, price in raw_data
]

cleaned_up=[]
for meters,age,downtown,industrial,suburb,price in pivoted:
    cleaned_up.append((meters/100,age/100,downtown,industrial,suburb,price/100))

meters_weight=0.0
age_weight=0.0
age_squared_weight=0.0
downtown_weight=0.0
industrial_weight=0.0
suburb_weight=0.0

for i in range(max_epochs):
    meters_weight_gradient=0.0
    age_weight_gradient=0.0
    age_squared_weight_gradient=0.0
    downtown_weight_gradient=0.0
    industrial_weight_gradient=0.0
    suburb_weight_gradient=0.0

    for meters,age,downtown,industrial,suburb,price in cleaned_up:
        prediction=meters_weight*meters+age_weight*age+age_squared_weight*(age**2)+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
        error=prediction-price

        meters_weight_gradient+=error*meters
        age_weight_gradient+=error*age
        age_squared_weight_gradient+=error*(age**2)
        downtown_weight_gradient+=error*downtown
        industrial_weight_gradient+=error*industrial
        suburb_weight_gradient+=error*suburb

    meters_weight-=meters_weight_gradient*learning_rate*(2/n)
    age_weight-=age_weight_gradient*learning_rate*(2/n)
    age_squared_weight-=age_squared_weight_gradient*learning_rate*(2/n)
    downtown_weight-=downtown_weight_gradient*learning_rate*(2/n)
    industrial_weight-=industrial_weight_gradient*learning_rate*(2/n)
    suburb_weight-=suburb_weight_gradient*learning_rate*(2/n)

meters=80
age=30
downtown=0
industrial=0
suburb=1

prediction=meters_weight*meters/100+age_weight*age/100+age_squared_weight*((age/100)**2)+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
print(meters_weight,age_weight,age_squared_weight,downtown_weight,industrial_weight,suburb_weight)
print(prediction*100)
