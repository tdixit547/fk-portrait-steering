# Can a judge learn somebody's taste?

## Invented users, whose taste is known exactly

One always prefers the warmer of two portraits, one the colder, one the brighter, one the darker. Each showed the judge 8 pairs of portraits. Then the judge had to say which of two portraits of other people this user would prefer, 192 times per user. Guessing gives 50%.

| Judge | warm light or cold light | bright light or dark light | Time per picture |
|---|---|---|---|
| Large: learn-user-pref, 8 billion numbers, trained for this | **50%** (50% to 51%) | **50%** (50% to 50%) | 0.33 s |
| Small: the way from the disliked to the liked pictures, in the eyes of PickScore and a light meter | **99%** (98% to 100%) | **96%** (92% to 100%) | 0.03 s |
| The small one without its light meter | **65%** (58% to 72%) | **57%** (50% to 64%) | 0.03 s |
| The small one for a laptop, with a smaller CLIP model | **99%** (97% to 100%) | **97%** (94% to 100%) | 0.01 s |

Each taste is counted together with its opposite, so a judge that only follows a taste of its own gets 50%. 95% intervals over the pairs of face and look. The light meter reads exactly what these users care about. So for the small judge the question was only whether 8 pairs are enough to find out what that is.

## Real people

70 people who chose between pictures on the website Pick-a-Pic. The judge saw 8 pairs with the choice of a person, and had to guess what the same person chose in another pair (456 questions). The pictures show anything, not only portraits. Only questions with two pictures that aren't among the examples.

| Judge | Right | Right together with the average taste | Gain from knowing the person |
|---|---|---|---|
| Large: learn-user-pref, 8 billion numbers, trained for this | **65%** (60% to 70%) | **69%** (64% to 74%) | +1.2% (-1.8% to +4.2%) |
| Small: the way from the disliked to the liked pictures, in the eyes of PickScore and a light meter | **62%** (57% to 67%) | **69%** (64% to 74%) | +1.2% (-2.8% to +5.2%) |
| The small one without its light meter | **66%** (62% to 71%) | **70%** (65% to 74%) | +1.7% (-1.1% to +4.6%) |
| What people like on average (PickScore), knowing nothing about this person | **68%** (63% to 73%) |  |  |

95% intervals over the people. PickScore was trained on choices from the same website, so it may know some of these pictures already.

## Portraits for two users with opposite tastes

The same people and the same noise, for the user who likes warm light and for the one who likes cold light. The small judge knows them from their 8 pairs. Their taste joins the three usual judges and counts as much as likeness.

| | How much warmer the first user's portraits are | Likeness of the portraits | Lighting of the portraits | Quality of the portraits |
|---|---|---|---|---|
| Choosing from 4 plain portraits | **+1.17 (+0.71 to +1.62)** | +0.23 (+0.13 to +0.33) | +0.30 (+0.12 to +0.48) | +0.23 (+0.07 to +0.39) |
| When: weak portraits are dropped along the way | **+1.36 (+0.85 to +1.87)** | +0.17 (-0.04 to +0.37) | +0.31 (-0.09 to +0.72) | -0.07 (-0.34 to +0.20) |
| One light: nobody is dropped, all get the best light | **+1.19 (+0.78 to +1.61)** | +0.07 (-0.41 to +0.55) | +0.39 (+0.08 to +0.70) | +0.42 (+0.05 to +0.79) |

In standard deviations between plain portraits (for warmth, 1 is 5.7 units of b*). The marks compare with an average plain portrait of the same face and look.

![for two users](taste.jpg)

Not hand-picked: one look per face in a fixed order. What the judge was shown by the user who likes warm light:

![eight pairs](eight_pairs.jpg)
