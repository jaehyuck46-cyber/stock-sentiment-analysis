import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup
from transformers import pipeline

# 1. 주가 데이터
ticker = yf.Ticker("003490.KS")
df = ticker.history(period="3mo")

# 2. 뉴스 가져오기
def get_korean_air_news():
    url = "https://news.google.com/rss/search?q=Korean+Air&hl=en&gl=US&ceid=US:en"
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'xml')
    news_list = []
    for item in soup.find_all('item')[:10]:
        title = item.title.text
        pub_date = item.pubDate.text
        news_list.append({'title': title, 'date': pub_date})
    return pd.DataFrame(news_list)

news_df = get_korean_air_news()

# 3. 감성 분석
sentiment_pipeline = pipeline("text-classification", model="ProsusAI/finbert")

results = []
for title in news_df['title']:
    result = sentiment_pipeline(title[:512])[0]
    label = result['label']
    score = result['score']
    if label == 'positive':
        emoji = "긍정 😊"
    elif label == 'negative':
        emoji = "부정 😞"
    else:
        emoji = "중립 😐"
    results.append({'title': title, 'sentiment': emoji, 'score': score})

result_df = pd.DataFrame(results)
result_df['date'] = pd.to_datetime(news_df['date'], format='mixed')
result_df['date'] = result_df['date'].dt.tz_localize(None).dt.normalize()

def to_score(sentiment):
    if '긍정' in sentiment:
        return 1
    elif '부정' in sentiment:
        return -1
    else:
        return 0

result_df['score_num'] = result_df['sentiment'].apply(to_score)

# 4. 시각화
stock_df = df[['Close']].copy()
stock_df.index = stock_df.index.tz_localize(None).normalize()
daily_sentiment = result_df.groupby('date')['score_num'].mean()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(stock_df.index, stock_df['Close'], color='steelblue', linewidth=2)
ax1.set_title('대한항공 주가')
ax1.set_ylabel('주가 (원)')
ax1.grid(True)

colors = ['red' if x < 0 else 'green' if x > 0 else 'gray' for x in daily_sentiment.values]
ax2.bar(daily_sentiment.index, daily_sentiment.values, color=colors)
ax2.set_title('뉴스 감성 점수')
ax2.set_ylabel('감성 (-1=부정, 0=중립, 1=긍정)')
ax2.grid(True)

plt.tight_layout()
plt.show()
