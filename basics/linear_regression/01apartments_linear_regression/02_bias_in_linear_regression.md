# 2 - bias

Previously we were dealing with something that in the real world is usually simple to predict and reason about, specially given our simplifications. But sometimes in real life, we can't just predict using weights on existing things, some things have a built-in offset in real life.

To understand that better, lets use this data 

```python
# Dataset 1: Running sessions (speed_kmh, avg_heart_rate_bpm)
hr_data = [
    (6.0, 119), (7.5, 132), (8.5, 138), (9.5, 147),
    (10.5, 153), (11.5, 162), (12.5, 168), (14.0, 181),
]
```

So there you have it. Heart rates with relation to the speed at which you are running. Quick question - if you are running is your heart rate 0? OF COURSE Not. So sometimes, instead of our formula being just prediction=weight\*variable, we introduce this thing called bias, so the formula looks like prediction=weight\*variable+bias. 

---

But before I prove to you that that's important, lets try to predict those heart rates without actually introducing the bias, first, lets prep our data and train our model using MSE(because I am lazy and it is less code):

```python
hr_data = [
    (6.0, 119), (7.5, 132), (8.5, 138), (9.5, 147),
    (10.5, 153), (11.5, 162), (12.5, 168), (14.0, 181),
]
n=len(hr_data)
learning_rate=0.001
max_epochs=10000

cleaned_up=[]
for speed,rate in hr_data:
    cleaned_up.append((speed,rate/10))

speed_weight=0.0

for i in range(max_epochs):
    speed_weight_gradient=0.0

    for speed,rate in cleaned_up:
        prediction=speed_weight*speed
        error=prediction-rate

        speed_weight_gradient+=error*speed

    speed_weight-=speed_weight_gradient*learning_rate*(2/n)

speed=0

prediction=speed_weight*speed
print(speed_weight)
print(prediction*10)
```

Well aint that weird. A human's heart rate is never 0. But of course, thats us fucking with the model - lets try to see what happens if I do with speed=1

```python
speed=1

prediction=speed_weight*speed
print(prediction*10)
```

Well. Thats also weird - does it even make sense for that to happen? Lets plot our prediction function to see what is going on:

```
      ▲  heart rate (bpm) = 1.457·speed·10
      │
      │
 200  ┤                                                    ..''
      │                                              ...'''
 160  ┤                                         ..'''
      │                                   ...'''
 120  ┤                              ..'''
      │                        ...'''
  80  ┤                   ..'''
      │             ...'''
  40  ┤        ..'''
      │  ...'''
   0  ●───────┴───────┴───────┴───────┴───────┴───────┴───────┴──▶ speed (km/h)
      0       2       4       6       8       10      12      14
```

---

See how it starts at 0? Thats because it has no variable to introduce the offset, commonly called bias. Now lets add bias and see what happens then


```python
hr_data = [
    (6.0, 119), (7.5, 132), (8.5, 138), (9.5, 147),
    (10.5, 153), (11.5, 162), (12.5, 168), (14.0, 181),
]
n=len(hr_data)
learning_rate=0.001
max_epochs=10000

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
```

if you look now, you will have a bias of ~5. Thats what the model has come up with after looking at our small and dumb dataset, but if we had enough data, it would have managed to come up with a roughly representative bias. Now lets see what changed in our plot:

```
      ▲  heart rate (bpm) = (0.977·speed + 5.101)·10
      │
      │
 200  ┤
      │                                                ....''''
 160  ┤                                        ....''''
      │                                ....''''
 120  ┤                        ....''''
      │               .....''''
  80  ┤       ....''''
      ●...''''
  40  ┤
      │
   0  └───────┴───────┴───────┴───────┴───────┴───────┴───────┴──▶ speed (km/h)
      0       2       4       6       8       10      12      14
```

---

So now the bias is sitting at roughly~50bpm. But shouldn't it be more? Well that is probably because up until now, I have been lazing about how to actually fine tune epochs. Since I still dont know how, I will just slap a bigger number and see if it changes - lets try 100.000

Oh now it comes out as roughly 73bpm. That looks better - lets see what happens if I make it bigger again, to 1m. 

```
      ▲  heart rate (bpm) = (0.762·speed + 7.384)·10
      │
      │
 200  ┤
      │                                                  .....'
 160  ┤                                        .....'''''
      │                             .....''''''
 120  ┤                  ......'''''
      │        .....'''''
  80  ●...'''''
      │
  40  ┤
      │
   0  └───────┴───────┴───────┴───────┴───────┴───────┴───────┴──▶ speed (km/h)
      0       2       4       6       8       10      12      14
```

Oh well the value is still the same, because 100k was enough to fully minimize our loss function. Since I still dont know if there is an intelligent way of doing that, lets stay with that for now. 

So, so far we have seen that it is important to deal with this thing called bias. lets end here for this one