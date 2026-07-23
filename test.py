from openai import OpenAI

client = OpenAI(base_url='https://api.gapgpt.app/v1', api_key='sk-nWtPNrGS8Cxa7O34Kp9fyOMt9xYVdo1XNGSM9EzA2UpQnGhU')

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "سلام!"}
    ]
)

print(response.choices[0].message.content)
