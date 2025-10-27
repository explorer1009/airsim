
import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD

# Load data
train = pd.read_csv('/home/aistudio/train.csv')
valid = pd.read_csv('/home/aistudio/valid_full.csv')
test = pd.read_csv('/home/aistudio/test.csv')
user = pd.read_csv('/home/aistudio/user.csv')
book = pd.read_csv('/home/aistudio/book.csv')

user.rename(columns={'借阅人': 'user_id'}, inplace=True)

# Compute rating = count + renews
group_count = train.groupby(['user_id', 'book_id']).size().reset_index(name='count')
group_renew = train.groupby(['user_id', 'book_id'])['续借次数'].sum().reset_index(name='renew')
group = group_count.merge(group_renew, on=['user_id', 'book_id'], how='left').fillna(0)
group['rating'] = group['count'] + group['renew']
group = group[['user_id', 'book_id', 'rating']]

# Prepare surprise data
reader = Reader(rating_scale=(group['rating'].min(), group['rating'].max()))
data = Dataset.load_from_df(group, reader)
trainset = data.build_full_trainset()

# Train SVD
algo = SVD(n_factors=50, n_epochs=30, verbose=False)
algo.fit(trainset)

# User history
train_user_books = train.groupby('user_id')['book_id'].apply(set).to_dict()

# Popular book for cold start
popular_book = group.groupby('book_id')['rating'].sum().sort_values(ascending=False).index[0]

# Function to get top book
def get_top_book(u, exclude_history=True):
    if u not in trainset._raw2inner_id_users:
        return popular_book
    inner_u = trainset.to_inner_uid(u)
    preds = []
    history = train_user_books.get(u, set())
    for inner_i in range(trainset.n_items):
        raw_i = trainset.to_raw_iid(inner_i)
        if exclude_history and raw_i in history:
            continue
        est = algo.predict(u, raw_i).est
        preds.append((est, raw_i))
    if not preds:
        return popular_book
    return max(preds)[1]

# Compute repeat rate in valid
valid_set = set(zip(valid['user_id'], valid['book_id']))
repeat = sum(1 for u, b in valid_set if u in train_user_books and b in train_user_books[u])
repeat_rate = repeat / len(valid_set) if valid_set else 0

# Choose exclude based on repeat rate (if low, exclude history)
exclude = repeat_rate < 0.1  # Assume low from typical library data, adjust if needed

# Get unique test users
unique_test_users = sorted(test['user_id'].unique())

# Generate recommendations
rec = []
for u in unique_test_users:
    b = get_top_book(u, exclude_history=exclude)
    rec.append((u, b))

# Output
df_out = pd.DataFrame(rec, columns=['user_id', 'book_id'])
df_out.to_csv('submission.csv', index=False)