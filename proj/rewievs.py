import requests
import joblib
 
model = joblib.load("src/steamReviews/sentiment_model.pkl")
vectorizer = joblib.load("src/steamReviews/tfidf_vectorizer.pkl")


def get_appid(game_name): 
    url = "https://steamcommunity.com/actions/SearchApps/" + game_name
    r = requests.get(url)
    data = r.json()
    if not data:
        return None
    return data[0]["appid"]


def get_reviews(appid, limit=1000):
    reviews = []
    cursor = "*"

    while len(reviews) < limit:
        url = f"https://store.steampowered.com/appreviews/{appid}"

        params = {
            "json": 1,
            "language": "all",
            "num_per_page": 100,
            "cursor": cursor
        }

        response = requests.get(url, params=params)
        data = response.json()

        summary = data.get("query_summary", {})
 
        print("positive:", summary.get("total_positive", 0))    
        print("negative:", summary.get("total_negative", 0)) 
        print("total:", summary.get("total_reviews", 0)) 
        batch = data.get("reviews", [])

        if not batch:
            break

        for review in batch:
            reviews.append(review["review"])

            if len(reviews) >= limit:
                break

        cursor = data.get("cursor")

        if not cursor:
            break

    return reviews


def predict_sentiment(reviews): 
    X = vectorizer.transform(reviews)
    preds = model.predict(X)
    return preds


def analyze_game(game_name):
    appid = get_appid(game_name)
    if not appid:
        print("Nie znaleziono gry")
        return

    print(f"AppID: {appid}")

    reviews = get_reviews(appid, limit=200)
    if not reviews:
        print("Nie znależiono opińj")
        return

    preds = predict_sentiment(reviews)

    positive = sum(preds == "Positive")
    negative = sum(preds == "Negative")

    print(f"Ilosć opińj: {len(reviews)}")
    print(f"Positive: {positive}")
    print(f"Negative: {negative}")


if __name__ == "__main__":
    game = input("Wpisz grę: ")
    analyze_game(game)