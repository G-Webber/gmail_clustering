import time
import os
from dotenv import load_dotenv

from collections import defaultdict
import json
import pandas as pd
import re
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
import numpy as np

import os.path
import base64
import matplotlib.pyplot as plt
#import google.generativeai as genai
from google import genai
from google.genai import types
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

load_dotenv(dotenv_path="creds/.env")
# Access the key
api_key = os.getenv("GOOGLE_API_KEY")

# If modifying scopes, delete token.json
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def get_all_messages(service, label_id):
    """Fetch all messages for a given label, handling pagination."""
    all_messages = []
    page_token = None

    while True:
        response = service.users().messages().list(
            userId='me',
            labelIds=[label_id],
            pageToken=page_token
        ).execute()

        msgs = response.get('messages', [])
        all_messages.extend(msgs)

        page_token = response.get('nextPageToken')
        if not page_token:
            break

    return all_messages

def get_message_body(msg_data):
    """Extract the plain text body from a Gmail message."""
    parts = msg_data.get("payload", {}).get("parts", [])
    if not parts:
        # Sometimes the body is directly in payload
        data = msg_data.get("payload", {}).get("body", {}).get("data")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        return ""
    
    for part in parts:
        if part.get("mimeType") == "text/plain":
            data = part.get("body", {}).get("data")
            if data:
                return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
    return ""

def get_emails():
    creds = None
    creds_path = "creds/googleusercontent.json"  # your credentials file
    outdict = {}

    # Load or refresh token
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(creds_path, SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())

    service = build('gmail', 'v1', credentials=creds)

    # List all labels to find the ID for "google alerts"
    labels = service.users().labels().list(userId='me').execute()
    for label in labels['labels']:
        print(f"{label['name']} -> {label['id']}")

    # Replace with the actual label ID for "google alerts"
    label_id = "Label_8789653690179086669"

    messages = get_all_messages(service,label_id)

    print(f"Found {len(messages)} messages with label 'google alerts'")

    for msg in messages:
        msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
        snippet = msg_data.get('snippet', '')
        if snippet.startswith("Google &quot;Gen Ai&quot;| &quot;generative ai&quot"):
            body_text = get_message_body(msg_data)
            print(f"Snippet: {snippet}\n{'-'*40}")
            outdict[msg_data['internalDate']] = {"body_text" : body_text, "snippet" : snippet}
    with open("messaged.json", "w", encoding="utf-8") as f:
        json.dump(outdict, f, indent=4, ensure_ascii=False)

def get_articles():
    # Load your JSON file
    with open("messaged.json", "r", encoding="utf-8") as f:
        alerts = json.load(f)

    rows = []

    for msg_id, content in alerts.items():
        body = content["body_text"]

        # Split articles by URLs (each article ends before a <https://...>)
        # This regex finds blocks of text ending before a link
        articles = re.split(r"<https?://[^\s>]+>", body)

        for article in articles:
            # Clean up: strip whitespace, skip headers/unsubscribe/footer
            article = article.strip()
            if not article or article.startswith("===") or "Unsubscribe" in article:
                continue

            rows.append({
                "date_id": msg_id,
                "article": article
            })

    # Create DataFrame
    df = pd.DataFrame(rows)
    df.index += 1  # start index at 1

    df["date"] = pd.to_datetime(df["date_id"].astype(int), unit="ms")

    # Reorder columns for clarity
    df = df[["date", "date_id", "article"]]
    return df

def get_embeddings_clusters(df):
    # Configure Gemini

    # Assume df["article"] contains your parsed articles
    texts = df["article"].tolist()
    client = genai.Client()
    # Step 1: Generate embeddings
# Embed all contents in a single, efficient call
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts, # Pass the list of texts here
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT" # Specify the use case for better quality
        )
    )

    embeddings = [np.array(e.values) for e in result.embeddings]
    df["embeddings"] = embeddings

    # Step 2: Cluster with KMeans
    num_clusters = 10
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    clusterer = DBSCAN(eps=0.5, min_samples=10, metric='euclidean')
    labels = clusterer.fit_predict(embeddings)
    df["clusterdb"] = labels
    df["clusterkn"] = kmeans.fit_predict(embeddings)
    df.to_csv('data/dataembedding_clusters.csv')
    return df
    # Step 3: Inspect results

def name_clusters(df):
    """
    Concatenate articles per cluster and ask Gemini to describe each cluster.
    Returns a dict {cluster_id: cluster_name}.
    """
    
    client = genai.Client()
    cluster_names = {}

    for cluster_id in sorted(df["clusterkn"].unique()):
        # Concatenate all articles in this cluster
        articles = df[df["clusterkn"] == cluster_id]["article"].tolist()
        text_blob = "\n\n".join(articles)

        # Prompt Gemini to describe the cluster
        prompt = (
            "task one: Summarize the main theme of these articles in 5 words or fewer.like a descriptive cluster label."
             "task two: if there are more that one strong theme list the top 3, you must still do task one fully."
            "there is the article headings and snippets:\n\n" + text_blob
        )

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash", 
                contents=prompt
            )
            cluster_names[cluster_id] = response.text.strip()
        except Exception as e:
            cluster_names[cluster_id] = f"Error: {e}"

    return cluster_names


def pivot_clusters(df):
    df["month"] = df["date"].dt.to_period("M")

# Step 3: Pivot to get counts per cluster per month
    pivot = pd.pivot_table(
        df,
        index="month",
        columns="clusterkn",
        values="date_id",
        aggfunc="count",
        fill_value=0
    )
    pivot.to_csv('data/pivot.csv')
    return pivot

def draw_stached_area(pivot = None):
    if pivot == None:
        try:
            pivot = pd.read_csv('data/pivot.csv')
    # Step 1: Normalize each row to percentages
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    # Step 2: Plot stacked area chart
    plt.figure(figsize=(10,6))
    pivot_pct.plot.area(alpha=0.7)

    # Step 3: Customize chart
    plt.title("Cluster Distribution per Month (Stacked %)")
    plt.xlabel("Month")
    plt.ylabel("Percentage of Articles")
    plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # df = get_articles()
    # df = df[~df["article"].isin([
    #     "Create another Google Alert:",
    #     "Sign in to manage your alerts:"
    # ])]
    # df = df[df['date']>'2025-01-01 00:00:00']
    # get_embeddings_clusters(df)
    # df = pd.read_csv('data/dataembedding_clusters.csv')
    # clusternames = name_clusters(df)
    # print(clusternames)


