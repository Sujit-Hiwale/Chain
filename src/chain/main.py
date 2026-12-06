import uuid
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()

llm = init_chat_model(model="google_genai:gemini-3.5-flash-lite")

knowledge_base = [
    "The Solar System consists of the Sun, eight planets, dwarf planets, moons, asteroids, and comets.",

    "Mercury is the closest planet to the Sun. It completes one orbit around the Sun in approximately 88 Earth days.",

    "Venus is the hottest planet in the Solar System because its thick carbon dioxide atmosphere traps heat through the greenhouse effect.",

    "Earth is the third planet from the Sun and the only known planet to support life.",

    "Mars is known as the Red Planet because of the iron oxide present on its surface. It has two moons named Phobos and Deimos.",

    "Jupiter is the largest planet in the Solar System. Its Great Red Spot is a massive storm that has existed for centuries.",

    "Saturn is famous for its spectacular ring system, which consists primarily of ice particles and rocky debris.",

    "Uranus rotates on its side, with an axial tilt of approximately 98 degrees.",

    "Neptune is the farthest recognized planet from the Sun and experiences extremely powerful winds.",

    "Pluto was reclassified as a dwarf planet in 2006 by the International Astronomical Union.",

    "The Sun is a star composed primarily of hydrogen and helium. It generates energy through nuclear fusion.",

    "The Moon is Earth's only natural satellite. Its gravitational influence is the primary cause of ocean tides on Earth.",

    "A black hole is a region of spacetime where gravity is so strong that nothing, including light, can escape from within its event horizon.",

    "A neutron star is an extremely dense stellar remnant formed when certain massive stars collapse after a supernova explosion.",

    "A supernova is a powerful stellar explosion that can release enormous amounts of energy and distribute heavy elements into space.",

    "The Milky Way is a barred spiral galaxy containing our Solar System and hundreds of billions of stars.",

    "Andromeda is the nearest major galaxy to the Milky Way, located approximately 2.5 million light-years away.",

    "A light-year is a unit of distance representing how far light travels in one year, approximately 9.46 trillion kilometers.",

    "The Big Bang theory describes the expansion of the universe from an extremely hot and dense early state approximately 13.8 billion years ago.",

    "Dark matter is an invisible form of matter inferred from its gravitational effects on galaxies and other cosmic structures.",

    "Dark energy is the name given to the unknown phenomenon associated with the accelerating expansion of the universe.",

    "An exoplanet is a planet that orbits a star outside our Solar System.",

    "The International Space Station is a research laboratory orbiting Earth at an average altitude of approximately 400 kilometers.",

    "Apollo 11 was the first crewed mission to land on the Moon in July 1969. Neil Armstrong and Buzz Aldrin walked on its surface.",

    "Chandrayaan-3 successfully landed near the Moon's south polar region on August 23, 2023, making India the fourth country to achieve a soft lunar landing.",

    "Mangalyaan, also known as the Mars Orbiter Mission, entered Mars orbit on September 24, 2014. It was India's first interplanetary mission.",

    "The James Webb Space Telescope observes the universe primarily using infrared light, allowing scientists to study distant galaxies and exoplanet atmospheres.",

    "Voyager 1 was launched in 1977 and entered interstellar space in 2012.",

    "A comet is a celestial object composed primarily of ice, dust, and rock. It can develop a glowing tail when approaching the Sun.",

    "The asteroid belt is located primarily between the orbits of Mars and Jupiter."
]

vector_store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
vector_store.add_documents([Document(page_content = text) for text in knowledge_base])

class IntentClassifier(BaseModel):
    message_intent: Literal['chat', 'knowledge'] = Field(..., description='Classify whether the user want to just chat or ask for knowledge in the project.')

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None

def classify_intent(state: State):
    structured_llm = llm.with_structured_output(IntentClassifier)

    result = structured_llm.invoke([
        {'role': 'system', 'content': 'Determine / classify whether the user wants to chat ("chat") or retrieve knowledge ("knowledge").'},
        {'role': 'user', 'content' : state['messages'][-1].content}
    ])

    return {'message_intent': result.message_intent}

def prompt_llm_chat(state: State):
    messages = [{'role': 'system', 'content': 'You are a talkative agent. Be nice.'}] + state['messages']

    response = llm.invoke(messages)

    return {'messages': [response]}
def prompt_llm_rag(state: State):
    query = state['messages'][-1].content
    documents = vector_store.similarity_search(query, k=3)

    context = '\n'.join(f'{doc.page_content}' for doc in documents)

    messages = [{'role': 'system', 'content': f'You are a RAG agent. Answer the user using only the context below. If the answer is not in it, say you don\'t know.\n\nContext:{context}"'}] + state['messages']

    response = llm.invoke(messages)

    return {'messages': [response]}

graph_builder = StateGraph(State)

graph_builder.add_node('classifier', classify_intent)
graph_builder.add_node('chat_agent', prompt_llm_chat)
graph_builder.add_node('rag_agent', prompt_llm_rag)
graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges('classifier', lambda state: state['message_intent'], {'chat': 'chat_agent', 'knowledge': 'rag_agent'})
graph_builder.add_edge('chat_agent', END)
graph_builder.add_edge('rag_agent', END)

checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

graph.get_graph().draw_mermaid_png(output_file_path = 'graph.png')

config = {'configurable': {'thread_id': uuid.uuid4()}}

while True:
    user_message = input('Enter your Message: ')
    result = graph.invoke({'messages': [{'role': 'user', 'content': user_message}]}, config=config)

    print(result['messages'][-1].text)