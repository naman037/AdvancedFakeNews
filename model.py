import pandas as pd

print("Loading massive datasets. This might take a second...")

# 1. Load both CSV files into their own boxes
real_news = pd.read_csv("True.csv")
fake_news = pd.read_csv("Fake.csv")

# 2. Add our 'Answer Key' labels so the AI knows which is which!
# We give Real news a 1, and Fake news a 0
real_news["label"] = 1
fake_news["label"] = 0

# 3. Glue the two spreadsheets together, one on top of the other
all_news = pd.concat([real_news, fake_news])

# 4. Shuffle the deck! (If we don't shuffle, the AI reads 20k real ones, then 20k fake ones and gets confused)
all_news = all_news.sample(frac=1).reset_index(drop=True)

# 5. Prove that it worked by printing the total number of articles and the top 5 rows
print("Total articles loaded:", len(all_news))
print(all_news.head())