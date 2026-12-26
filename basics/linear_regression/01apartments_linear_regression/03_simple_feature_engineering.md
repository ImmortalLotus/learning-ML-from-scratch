# Simple Feature Engineering

So now we have seen that bias matters, MSE and MAE as examples of loss functions and trained a couple models, right? Now lets look at what we gotta do for some examples that are a bit more complicated with regards to what we will call features from now on. A feature is anything that we can use as an input to our prediction.

Lets say this is our raw data

```python
# (size_m2, building_age_years, neighborhood, price_thousands)
# Real world: brand-new buildings are expensive, ~30-year-old buildings are the cheapest
# (dated, not historic), and 60+ year-old historic buildings get expensive again.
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
```

---

Here we have some interesting things to think about. First of which: how do we model categorical data into a number? Let's start with that, because that is actually simple data treatment, and then let's see what our predicition function chart looks like afterwards, just for funsies

You may thing - 'ah it's simple I just gotta turn those into an index based on the number of categories, so in this case suburb=1, etc etc.'. Well. You are WRONG, here is why: 

If you do that, given that these are inputs that will have a weight on them, you basically said that downtown=3 so downtown has more contributing value, which 1- not up to you to decide, this is Machine Learning, not Human Mistakes, and 2- will pollute the final results. Instead, we want to model the problem in a more intelligent format- either you are in a given category or NOT. If you are intelligent enough, you may see where this is going - it is either 0 or 1, True or False, yadayada. So we do: 


```python
categories=sorted(set(row[2] for row in raw_data))

pivoted = [
    (meters, age, *(int(neighborhood == cat) for cat in categories), price)
    for meters, age, neighborhood, price in raw_data
]

print(pivoted)
```

. Ngl I had too google that out - too used to polars QOL but for now I'm trying to keep it python only to torture myself like the og guys which probably had it somewhat worse than me (imagine using C++ for anything 🤢 - hope I don't suffer from my statement, but asof Dec 2026 its looking closer and closer that LLMs will just write bytecode or something before I get good enough to have serious ML contribs so not too worried.). Well anyways rant over. You can see that doing that is stupid simple.

---

So now lets say our prediction function is this : 

prediction=w1\*meters+w2\*age+w3\*suburb+w4\*downtown+w5\*industrial

Lets look at the plot of that for funsies:

```
        ▲ price (thousands)             D S I = real apartments                            ▓▓▓▓  ▓▓ downtown
   600  ┤                                                                            ▓▓▓▓▓▓▓▓▓
        │                                                                      ▓▓▓▓▓▓▓▓▓▓▓▓
        │                                                                ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
        │                                                 D        ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
        │                                                    ▓▓▓▓▓▓▓▓▓▓ S ▓▓▓▓▓▓▓▓
        │                                              ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓          ▒▒▒▒▒▒  ▒▒ suburb
        │                                        ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓       ▒▒▒▒▒▒▒▒▒▒
   500  ┤                                     ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓   ▒▒▒▒▒▒▒▒▒▒▒▒▒
        │                                  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒
        │                               ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ░  ░░ industrial
        │                             ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ D ▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒       ░░░░░░░
        │                          ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒    ░░░░░░░░░░  │
        │                       ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ D ▒▒▒▒▒▒▒▒▒▒▒▒▒ ░░░░ I ░░░░░░     │
        │                    ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░       │
        │                 ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░          │
   400  ┤              ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░             │
        │  D        ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░                │
        │         ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░                   │
        │      ▓▓▓▓▓▓▓▓▓▓▓▓ D  ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░                      │
        │   ▓▓▓▓▓▓▓▓▓       ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░ S ░░░░░░░░░░                        │
        │ ▓▓▓▓▓          ▒▒▒ S ▒▒▒▒▒ S ▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░                           │
        │             ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░░                              │
   300  ┤          ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░                                 │
        │        ▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░ I ░░░░░░░░░░░░░░░░░░                                    │
        │     ▒▒▒▒▒▒▒▒▒▒▒   ░░░░░░░░░░░░░░░░░░░░░░░░░░░│                                      │
        │  ▒▒▒▒▒▒▒▒      ░░░░░░░░░░░░░░░░░░░░░░░░      │                                      │
        │ ▒▒▒         ░░░░░░░░░░░░░░░ I ░░░            │                                      │
        │          ░░░░░░░░░░░░░░░░░░                  │                                      │
        │       ░░░░░░░░░░░░░░░                        │                                      │
        │     ░░░░░░░░░░░                   ···········│·                                     │
   200  ┤  ░░░░░░░░                ··········          │·············                         │
        │ ░░░             ··········                   │            ············              │
        │        ··········                            │                        ············  │
        │ ········                                     │                               ·······│
        50   ············                              │                      ··········       80
                   60    ············                  │             ··········      60
                              70    ·············      │    ··········     40
                                         80     ·······│·····     20
                        meters                       90                      age
```

Ok - stacked planes. Thats cool right? No particular reason to plot this. I just think it looks neat.

---

Now moving ahead, lets build the full thing and run some predictions-

```python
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
downtown_weight=0.0
industrial_weight=0.0
suburb_weight=0.0

for i in range(max_epochs):
    meters_weight_gradient=0.0
    age_weight_gradient=0.0
    downtown_weight_gradient=0.0
    industrial_weight_gradient=0.0
    suburb_weight_gradient=0.0

    for meters,age,downtown,industrial,suburb,price in cleaned_up:
        prediction=meters_weight*meters+age_weight*age+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
        error=prediction-price

        meters_weight_gradient+=error*meters
        age_weight_gradient+=error*age
        downtown_weight_gradient+=error*downtown
        industrial_weight_gradient+=error*industrial
        suburb_weight_gradient+=error*suburb

    meters_weight-=meters_weight_gradient*learning_rate*(2/n)
    age_weight-=age_weight_gradient*learning_rate*(2/n)
    downtown_weight-=downtown_weight_gradient*learning_rate*(2/n)
    industrial_weight-=industrial_weight_gradient*learning_rate*(2/n)
    suburb_weight-=suburb_weight_gradient*learning_rate*(2/n)

meters=80
age=30
downtown=0
industrial=0
suburb=1

prediction=meters_weight*meters/100+age_weight*age/100+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
print(meters_weight,age_weight,downtown_weight,industrial_weight,suburb_weight)
print(prediction*100)
```

---

Did you notice anything weird? Well possibly no, so let me make it clear for you - our current model is not considering age properly - if you look with your human eyes at our raw data, you will notice that the age data follows a bellcurve - older and newer buildings are worth more. Well then - how do we model this, since its not a linear properly? Well well . Just square age.

So prediction becomes 

prediction=meters_weight\*meters+age_weight\*age²+downtown_weight\*downtown+industrial_weight\*industrial+suburb_weight\*suburb

Shocker right. This is something that is commonly used in feature engineering when we know the structure of our properties.


```python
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
downtown_weight=0.0
industrial_weight=0.0
suburb_weight=0.0

for i in range(max_epochs):
    meters_weight_gradient=0.0
    age_weight_gradient=0.0
    downtown_weight_gradient=0.0
    industrial_weight_gradient=0.0
    suburb_weight_gradient=0.0

    for meters,age,downtown,industrial,suburb,price in cleaned_up:
        prediction=meters_weight*meters+age_weight*(age**2)+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
        error=prediction-price

        meters_weight_gradient+=error*meters
        age_weight_gradient+=error*(age**2)
        downtown_weight_gradient+=error*downtown
        industrial_weight_gradient+=error*industrial
        suburb_weight_gradient+=error*suburb

    meters_weight-=meters_weight_gradient*learning_rate*(2/n)
    age_weight-=age_weight_gradient*learning_rate*(2/n)
    downtown_weight-=downtown_weight_gradient*learning_rate*(2/n)
    industrial_weight-=industrial_weight_gradient*learning_rate*(2/n)
    suburb_weight-=suburb_weight_gradient*learning_rate*(2/n)

meters=80
age=30
downtown=0
industrial=0
suburb=1

prediction=meters_weight*meters/100+age_weight*((age/100)**2)+downtown_weight*downtown+industrial_weight*industrial+suburb_weight*suburb
print(meters_weight,age_weight,downtown_weight,industrial_weight,suburb_weight)
print(prediction*100)
```

wow shocker huh? Lets plot that prediction function - this time not just for funsies but for learning!

```
        ▲ price (thousands)             D S I = real apartments
        │                                                                                  ▓▓▓▓  ▓▓ downtown
        │                                                                           ▓▓▓▓▓▓▓▓▓▓
        │                                                                     ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
   600  ┤                                                              ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
        │                                                       ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
        │                                                 ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓      ▒▒  ▒▒ suburb
        │                                          ▓▓▓▓▓▓ D ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  ▒▒▒▒▒▒▒▒
        │                                       ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ S ▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒
        │                                     ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒
        │                                    ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒  ░░░  ░░ industrial
   500  ┤                                  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░
        │                                ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░ │
        │                              ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ D ▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░   │
        │                            ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░    │
        │                         ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ D ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░ I ░░░░░      │
        │                       ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░        │
        │                    ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░          │
   400  ┤                 ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░             │
        │  D           ▓▓▓▓▓▓▓▓▓▓    ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░               │
        │         ▓▓▓▓▓▓▓▓▓        ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░                  │
        │   ▓▓▓▓▓▓▓▓        D    ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░ S ░░░░░░░░░░░░░                     │
        │ ▓▓▓                S ▒▒▒▒▒ S ▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░░                        │
        │                  ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░                            │
   300  ┤               ▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░░                                 │
        │           ▒▒▒▒▒▒▒▒▒   ░░░░░ I ░░░░░░░░░░░░░░░│                                      │
        │     ▒▒▒▒▒▒▒▒        ░░░░░░░░░░░░░░░░░░       │                                      │
        │ ▒▒▒▒▒▒           ░░░░░░░░░░ I ░              │                                      │
        │              ░░░░░░░░░░░░                    │                                      │
        │          ░░░░░░░░░                           │                                      │
        │    ░░░░░░░░                           ····   │                                      │
   200  ┤ ░░░░░                       ···········  ····│·········                             │
        │                  ············                │        ··············                │
        │        ···········                           │                      ··············  │
        │ ········                                     │                               ·······│
        50   ··············                            │                     ···········       80
                   60      ··············              │          ············       60
                              70        ·············· │···········        40
                                         80          ··│·         20
                        meters                       90                      age
```

IT BENDS. Isn't that cool. So now you can observe what happens to the prediction function when we add features on different exponents.