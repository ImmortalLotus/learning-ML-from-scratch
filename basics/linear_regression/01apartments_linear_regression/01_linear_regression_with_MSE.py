# (size_m2, km_to_subway, price)
raw_data = [
    (42, 0.5, 295_000), (55, 1.2, 340_000), (68, 0.3, 435_000),
    (35, 3.8, 175_000), (80, 2.0, 440_000), (95, 0.8, 560_000),
    (50, 4.5, 210_000), (60, 1.5, 355_000), (110, 1.0, 620_000),
    (45, 2.5, 250_000), (72, 0.4, 450_000), (88, 3.2, 420_000),
    # Real high-value outliers (e.g., prime-location penthouses)
    (115, 0.2, 1_450_000),
    (120, 0.3, 1_600_000),
]

n=14
size_w=0
subway_w=0
learning_rate=0.01

max_epoch=10000

treated_data=[]
for size,subway,price in raw_data:
    size=size/100
    price=price/100_000
    treated_data.append((size,subway,price))

print(treated_data)

for epoch in range(max_epoch):        
    #reset gradients every epoch
    gradient_size_w,gradient_subway_w=0.0,0.0

    for size,subway,value in treated_data:
        prediction= size_w*size+subway_w*subway
        error=prediction-value

        gradient_size_w+=error*size
        gradient_subway_w+=error*subway


    size_w-=gradient_size_w*learning_rate* (2 / n)
    subway_w-=gradient_subway_w*learning_rate* (2 / n)



random_size=115
random_subway=0.2

prediction= size_w*random_size/100+subway_w*random_subway
print(prediction*100_000)