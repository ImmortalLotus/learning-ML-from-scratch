# Hi. 

This is my most unfiltered repo where I'll reason about stuff and ML. Not made for anyone but me and future me. Maybe I will send this to someone else someday.

---

# 1- Linear regression 101

Starting with a dumb example, lets say we want to forecast apartment prices, and we have inputs of apartment_size, and also distance from the subway. 

Lets reason about this like we have SOME\* mathemetical intuition of the problem, heavily simplifying it.

price=size\*magical_value+distance_to_subway\*magical_value

is what we would come up with, then. However thats weird, right? Shouldn't it be Negatively proportional to the distance to the subway? Well MAYBE. Thats for the magic to figure out (in this case, the linear regression 'model')

so now we know that price is basically the sum of the variables\*magical_numbers. Now, however, how do we get to the magical numbers? Through training. How do we train?

Well first we should reason a bit about the reverse. Lets say we already have a model. How do we know if the model is good or bad?

We first calculate how bad it is. To do that for ONE prediction, we do 

error=prediction-reality

But that doesn't say anything about the entire model, nor does it work very well because, honestly, what would a negative error even mean, right?. But regardless, it is something we can build on top off.

So given that we have the above, lets try then to calculate the avg model error. That sounds like a good thing we should figure out how to reduce, right? So lets go:

lets say that we have done N predictions, and we have an array of predictions and actual values.

```python
predictions=[...]
actual_values=[...]
for i in range(N):
    all_errors+=predictions[i]-actual_values[i]

avg_errors=all_errors/N
```

Can you spot the fuck up above? Well if you can good job but here is the fuck up:

some errors may come out positive or negative, weirding out the data

lets say, we had

error1=+90  
error2=-2  
error3=-90+

does it make any sense for our final mean to be -2/N? No, it does not. so we need to mod that.

```python
predictions=[...]
actual_values=[...]
for i in range(N):
    all_errors+=abs(predictions[i]-actual_values[i])

avg_errors=all_errors/N
```

So there we have it. A thing that we can use to calculate HOW BAD our model IS!!!!!!!!!!!!!. The one above is called MAE(Mean Absolute Error), and the overall concept here is something called a loss function.

---

So now we have something that lets us know if our model is bad, and we have variables magical_number1, and magical_number2, from the example before. What now? Well we have to figure out how to tie it all together, of course. To do that, lets build more mathematical intuition in how the MAE loss function works, by plotting it:

```
     ▲  L(error) = |error|
     │
   6 ┤╲                       ╱
     │ ╲                     ╱
     │  ╲                   ╱
     │   ╲                 ╱
   4 ┤    ╲               ╱
     │     ╲             ╱
     │      ╲           ╱
     │       ╲         ╱
   2 ┤        ╲       ╱
     │         ╲     ╱
     │          ╲   ╱
     │           ╲ ╱
   0 └┴───┴───┴───●───┴───┴───┴──▶ error
     -6  -4  -2   0   2   4   6
```

The one above is a plot of an MAE for a single input prediction(not our case at the moment) so that we can think about this more. Since we know that MAE for a single weight is expressed as 

error=abs(prediction-actual)

and we know that prediciton=some_value\*magic_number,

then we can do a very nasty simplification that math nerds may not like, but that kind of floats alongside what calculus teaches you to do with differentials:

error=abs(magical_number\*some_value), so lets plot what that looks like 
```
     ▲  L(w) = |w·x|
     │
     ┤╲                       ╱
     │ ╲                     ╱
     │  ╲                   ╱
     │   ╲                 ╱
     ┤    ╲               ╱
     │     ╲             ╱
     │      ╲           ╱
     │       ╲         ╱
     ┤        ╲       ╱
     │         ╲     ╱
     │          ╲   ╱
     │           ╲ ╱
   0 └────────────●────────────▶ w
                  0
```

Ok. so it is still a V for our weights, relative to the loss function. If you know about gradients, you know that getting the slope of the loss function will tell us wether we have to go right or left in the X axis in order to reach our peak(in this case, our bottom). 

So now, lets see. The differential of the loss function we have above is actually just (+1 or -1) \* value, relative to where we are, because its just abs(magical_number\*value). Now, lets start trying to get somewhere

For convenience, we will set our weights to =0 as part of our toy problem, but you could set them to any real number, with varying consequence(it may be inconvenient to train a model if its too big or small, 0 is a nice neutral number to use)

---

so lets take a look at our original problem, which is the apartments with size and distance to subway, and two magical_values, which we will call weights from now on (common terminology, and I dont feel like typing magical_value anymore). Since we know that the derivative of our loss function is just +1/-1, we just want to step in that direction, whichever it is, at the end of our first training run:

```python
size_weight=0.0
km_to_subway_weight=0.0

size_gradient=0.0
km_gradient=0.0

n=len(raw_data)

for size,km_to_subway,price in raw_data:
    prediction=size * size_weight + km_to_subway * km_to_subway_weight
    error=prediction-price

    step_towards=1 if error > 0 else (0 if error==0 else -1)

    size_gradient+=step_towards*size
    km_gradient+=step_towards*km_to_subway

size_weight-=size_gradient/n
km_to_subway_weight-=km_gradient/n
```

So there you have it:  
1- we predict with our weights  
2- we get the error  
3- we interpret the direction in which our error points at within the slope(+1/-1, very simple)  
4- we add that as the direction of our gradient descent, paired with the variable it is related to (so size for size. This is important because it is a multivariable gradient descent).  
5- we move our weights towards the bottom of the loss function(ie less loss) via moving it in the average direction the gradient is moving us towards.

---

That is ONE linear regression training step. But if you actually use Those weights above to predict, you will see that they are kind of bad. So here we have to introduce some extra goodies. The first of them is this guy called Learning Rate

The learning rate basically says this: how much should an individual training step affect our model?

There are some considerations to be made here: a learning_rate that is too small or conservative mandatorily means that we have to do MORE training steps, which can get very expensive very fast, and a big one may result in overshooting the minimum of the loss function- lets say the learning rate is 1000 but we are trying to predict something at the scale of 0.1 - we will keep dancing around the minimum of the loss function because our learning rate is too high - note that this specific wording: dancing around the minimum - is true because we are using MAE - other loss functions have different behavior around learning rates that are too high.

The learning rate by itself is going to affect how useful a training step is. And you guessed it - we do MANY of those to produce a proper model!

```python
learning_rate=0.01
size_weight=0.0
km_to_subway_weight=0.0
n=len(raw_data)

epochs=10000
for i in range(epochs):

    size_gradient=0.0
    km_gradient=0.0


    for size,km_to_subway,price in raw_data:
        prediction=size * size_weight + km_to_subway * km_to_subway_weight
        error=prediction-price

        step_towards=1 if error > 0 else (0 if error==0 else -1)

        size_gradient+=step_towards*size
        km_gradient+=step_towards*km_to_subway

    size_weight-=size_gradient/n*learning_rate
    km_to_subway_weight-=km_gradient/n*learning_rate
```

---

Got it? Alright - ML theory class over, lets talk about some stuff that you gotta do in real life based on your actual data. 

Our current toy data is this

```python
raw_data = [
    (42, 0.5, 295_000), (55, 1.2, 340_000), (68, 0.3, 435_000),
    (35, 3.8, 175_000), (80, 2.0, 440_000), (95, 0.8, 560_000),
    (50, 4.5, 210_000), (60, 1.5, 355_000), (110, 1.0, 620_000),
    (45, 2.5, 250_000), (72, 0.4, 450_000), (88, 3.2, 420_000),
]
```


If you tried to run the code before you may have ran into a couple of issues:  
1- nan, your worst enemy in Python land. Why? Well that is because our values are kind of too big at the moment.  
2- our inputs are in different scales(10/100, 0/10 and 100s of thousands), which makes actually calculating proper weights very awkward.

We need to normalize our data. For a problem like ours, where none of those values makes sense as 0, we can do simple,stupid:

just normalize everything to the scale of 0~10:

```python
for size,subway,price in raw_data:
    size=size/100
    price=price/100_000
    treated_data.append((size,subway,price))
```

That was the missing piece that you would need to consider, and these things - size, km_to_subway are called Features. The act of playing around with them to produce better models is called Feature Engineering.

---

Oh, Right. But how do we USE the model????

Well like this: 


```python
random_size=100
random_subway=17

prediction= size_w*random_size/100+subway_w*random_subway
print(prediction*100_000)
```

---

Ok, we have our model in place, so now lets try to predict. Let's say we found this awesome apartment that is like 115m² and 0.2kms away from the subway:


```python
random_size=115
random_subway=0.2

prediction= size_w*random_size/100+subway_w*random_subway
print(prediction*100_000)
```

You will see that it came out as ~600k. But ACTUALLY, when looking at the price website, it as 1m500k!!!!!!!!

So now we have a problem. Our model cannot deal very well with outliers, apparently, but lets actually fact check that - lets add two outliers to our training data and see what happens:

```python
raw_data = [
    (42, 0.5, 295_000), (55, 1.2, 340_000), (68, 0.3, 435_000),
    (35, 3.8, 175_000), (80, 2.0, 440_000), (95, 0.8, 560_000),
    (50, 4.5, 210_000), (60, 1.5, 355_000), (110, 1.0, 620_000),
    (45, 2.5, 250_000), (72, 0.4, 450_000), (88, 3.2, 420_000),
    # Real high-value outliers (e.g., prime-location penthouses)
    (115, 0.2, 1_450_000),
    (120, 0.3, 1_600_000),
]
```

Ok it nudged slightly up, but not much. If you are a math nerd you probably already figured out the reason, but let me lay it out for you> 

This is caused by the fact that our Loss Function, MAE, is a simple additive function - outliers get no extra oomph to say like 'hey I am a big deal, you should try to predict me'.

---

So what now? Well now we use Another loss function! Let's use the Mean Squared Error instead(MSE).

MSE is calculated as 

MSE=sum((error) \*\* 2) / n

So lets try that out, lets plot out the chart of the new loss function:

```
     ▲  L(error) = error²
     │
  36 ┤:.                                             .:
     │ :.                                           .:
     │  :.                                         .:
     │   ':                                       :'
  24 ┤    ':.                                   .:'
     │      :.                                 .:
     │       ':.                             .:'
     │         :.                           .:
  12 ┤          ':.                       .:'
     │            ':..                 ..:'
     │               ':..           ..:'
     │                  '':.......:''
   0 └┴───────┴───────┴───────●───────┴───────┴───────┴──▶ error
     -6      -4      -2       0       2       4       6
```

And relative to the weights, with the same simplification as before, error=weights\*some_value:

```
     ▲  L(w) = (w·x)²
     │
     ┤:.                                             .:
     │ :.                                           .:
     │  :.                                         .:
     │   ':                                       :'
     ┤    ':.                                   .:'
     │      :.                                 .:
     │       ':.                             .:'
     │         :.                           .:
     ┤          ':.                       .:'
     │            ':..                 ..:'
     │               ':..           ..:'
     │                  '':.......:''
   0 └────────────────────────●────────────────────────▶ w
                              0
```

---

So we have a U shape. So, let's use the calculus trick for getting differentials out of these exponent having functions>

simplifiying the thing above, we have 

L(W)=W², right? . And in calculus we can just do our fancy trick and move that to the left, so the differential is just W\*2, so lets see what one training set might look like now. Quick note before we do though, pay attention that unlike in MAE, where the differential is just +1/-1/0, here it is error \*2, not just 2. 

```python
size_weight=0.0
km_to_subway_weight=0.0

size_gradient=0.0
km_gradient=0.0

n=len(raw_data)

for size,km_to_subway,price in raw_data:
    prediction=size * size_weight + km_to_subway * km_to_subway_weight
    error=prediction-price

    size_gradient+=error*size
    km_gradient+=error*km_to_subway

size_weight-=2*size_gradient/n*learning_rate
km_to_subway_weight-=2*km_gradient/n*learning_rate
```

Before I continue with the explanation - I did the last weights part as is easier for me, but you may also commonly see it as 

```python
size_w-=gradient_size_w*learning_rate* (2 / n)
subway_w-=gradient_subway_w*learning_rate* (2 / n)
```

---

Moving ahead, I just noticed I forgot to explain WHY we would use MSE here. Its for a simple reason - as this is a quadratic function, bigger numbers get more interference in the model. OK explanation over on why to use MSE- now lets get it all and see what comes out, and if its better: 

```python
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
learning_rate=0.1

max_epoch=1000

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


print(size_w)
print(subway_w)

random_size=115
random_subway=0.2

prediction= size_w*random_size/100+subway_w*random_subway
print(prediction*100_000)
```


---

Well that looks a bit off though still right? You should see that its predicting that as around 1M, insetad of 1M500k. That is one of the limitations of linear models without bend ~ since our model is linear, the best we can do is tilt our line up or down, which actually is not really good as it makes it so that our model will either overprice or underprice things. The example above results in these weights size=9.369985616794601 km_to_subway=-0.8613021105188041 - lets plot our function now to see what it looks like

price=9.369985616794601\*size-0.8613021105188041\*km_to_subway

```
price = (9.37·size/100 - 0.861·km)·100k

                                                                     ████
                                                               ████████ │
                                                        ▓▓████████████  │
                                                  ▓▓▓▓▓▓▓▓▓█████████    │
                                           ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███████     │
                                     ▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓██████      │
        ▲                      ▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███        │
  1200k ┤               ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█         │
        │              ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓           │
  1000k ┤             ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓            │
        │           ░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓             │
   800k ┤          ░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓               / 0 km
        │        ░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓   │             /
   600k ┤       ░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓         │           / 1 km
        │      ░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒                │         /
   400k ┤    ░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒                      │       / 2 km
        │   ░░░░░░░░░░░░░░▒▒                            │     /
   200k ┤ ░░░░░░░░░░░                                   │   / 3 km
        │░░░░░░                                         │ /
      0 └───────────┴───────────┴───────────┴───────────┴──▶ size (m²)
        40          60          80         100         120  4 km
```

Well since I am using ascii it looks like its 'jagged', but those are supposed to be straight lines. Since we can't really do much about that(it is Linear Regression, not wavy regression(joke)), best we can do for now is settle with that.