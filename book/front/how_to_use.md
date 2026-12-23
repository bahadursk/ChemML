# How to Use This Book

Every chapter is a notebook. Read it here if you only want the argument, or press the 🚀 button at the top of the page to open it in **Google Colab** or **Binder** and run it in your browser. The ⬇️ button downloads the notebook so you can run it on your own machine. Nothing in the book needs a paid service, a licence key or a GPU.

## What you need to know already

Basic Python: variables, lists, dictionaries, `for` loops, `if` statements and writing a function. If you can read this and say what it prints, you are ready.

```python
masses = {"C": 12.011, "H": 1.008, "O": 15.999}
print(sum(masses[el] * n for el, n in [("C", 2), ("H", 6), ("O", 1)]))
```

Chemistry to the level of an undergraduate degree is assumed: structure, functional groups, acids and bases, equilibrium. No machine learning or cheminformatics is assumed anywhere.

## Reading paths

| If you are | Start at | Then |
|---|---|---|
| New to cheminformatics | Chapter 1 | Modules 1 → 2 → 3 in order, then 4 |
| Comfortable with RDKit | Chapter 9 | Modules 3 → 4 → 5 |
| Building a model this week | Chapter 13, with Chapter 19 beside it | then Module 4 in full |
| Reviewing or auditing someone's model | Chapters 19, 20, 22, 23 | then Module 7 |
| Teaching a course | Modules 1–4 make one semester | Modules 5–7 make a second |

## The track badges

```{admonition} 🔵 Foundations · basic Python is enough
:class: track-1
Nothing beyond the prerequisites above.
```
```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Assumes you can featurise a molecule and read a descriptor table.
```
```{admonition} 🟣 Research level · current practice and literature
:class: track-3
Methods as they are used and argued about in papers now.
```

## The recurring boxes

⚗️ **Chemistry notes** explain the science behind a calculation. 🤖 **ML corners** connect a topic forward to modelling. 📊 **Data notes** say where a dataset came from, what its licence is, and what it cannot tell you. ⚠️ **Warnings** mark the mistakes that cost people months.

## Exercises

Exercises are graded ★ (warm-up), ★★ (practice) and ★★★ (open-ended, closer to research). Worked answers to all of them are in [Appendix A1](../appendices/A1_solutions.md). Try them before you look; the answer you argue with teaches more than the one you read.

## A note on what the models in this book are for

Every prediction here is a teaching example. None of the models should be used to decide whether a compound is safe, effective or fit for any purpose in medicine, industry or the laboratory.
