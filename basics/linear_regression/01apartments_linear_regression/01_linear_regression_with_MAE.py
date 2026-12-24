raw_data = [
    (42, 0.5, 295_000), (55, 1.2, 340_000), (68, 0.3, 435_000),
    (35, 3.8, 175_000), (80, 2.0, 440_000), (95, 0.8, 560_000),
    (50, 4.5, 210_000), (60, 1.5, 355_000), (110, 1.0, 620_000),
    (45, 2.5, 250_000), (72, 0.4, 450_000), (88, 3.2, 420_000),
    # Real high-value outliers (e.g., prime-location penthouses)
    (115, 0.2, 1_450_000),
    (120, 0.3, 1_600_000),
]

learning_rate=0.01
size_weight=0.0
km_to_subway_weight=0.0
n=len(raw_data)


treated_data=[]
for size,subway,price in raw_data:
    size=size/100
    price=price/100_000
    treated_data.append((size,subway,price))

epochs=10000
for i in range(epochs):

    size_gradient=0.0
    km_gradient=0.0


    for size,km_to_subway,price in treated_data:
        prediction=size * size_weight + km_to_subway * km_to_subway_weight
        error=prediction-price

        step_towards=1 if error > 0 else (0 if error==0 else -1)

        size_gradient+=step_towards*size
        km_gradient+=step_towards*km_to_subway

    size_weight-=size_gradient/n*learning_rate
    km_to_subway_weight-=km_gradient/n*learning_rate

random_size=115
random_subway=0.2

prediction= size_weight*random_size/100+km_to_subway_weight*random_subway
print(prediction*100_000)