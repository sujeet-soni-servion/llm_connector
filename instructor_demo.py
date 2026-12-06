import instructor
from openai import OpenAI
from pydantic import BaseModel

class UserInfo(BaseModel):
    name: str
    age: int

class User(BaseModel):
    name: str
    age: int

client=instructor.from_openai(OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
))

user=client.chat.completions.create(
    model="gemma4",
    response_model=UserInfo,
    messages=[{"role":"user", "content":"Karan Singh is 25 years old."}],
)

print(user)



users=client.chat.completions.create_iterable(
    model="gemma4",
    messages=[{"role":"user", "content":"Create 2 fictional users. Each must have a name and an integer age."}],
    response_model=User,
    max_retries=3
)

for u in users:
    print(u)