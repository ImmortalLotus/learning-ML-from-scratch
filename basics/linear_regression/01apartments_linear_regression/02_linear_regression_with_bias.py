
hr_data = [
    (6.0, 119), (7.5, 132), (8.5, 138), (9.5, 147),
    (10.5, 153), (11.5, 162), (12.5, 168), (14.0, 181),
]
n=len(hr_data)
learning_rate=0.001
max_epochs=100000

cleaned_up=[]
for speed,rate in hr_data:
    cleaned_up.append((speed,rate/10))

speed_weight=0.0
bias_w=0.0


for i in range(max_epochs):
    speed_weight_gradient=0.0
    bias_w_gradient=0.0

    for speed,rate in cleaned_up:
        prediction=speed_weight*speed+bias_w
        error=prediction-rate

        speed_weight_gradient+=error*speed
        bias_w_gradient+=error

    speed_weight-=speed_weight_gradient*learning_rate*(2/n)
    bias_w-=bias_w_gradient*learning_rate*(2/n)

speed=0

prediction=speed_weight*speed+bias_w
print(speed_weight)
print(prediction*10)