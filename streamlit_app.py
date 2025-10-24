import os
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.tools.retriever import create_retriever_tool
from langchain.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.utilities import SerpAPIWrapper
from langchain.agents import Tool
import tempfile

# ✅ 환경 설정
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ✅ SerpAPI 웹 검색 툴 정의
def search_web():
    search = SerpAPIWrapper()
    
    def run_with_source(query: str) -> str:
        results = search.results(query)
        organic = results.get("organic_results", [])
        formatted = []
        for r in organic[:5]:
            title = r.get("title")
            link = r.get("link")
            source = r.get("source")
            snippet = r.get("snippet")
            if link:
                formatted.append(f"- [{title}]({link}) ({source})\n  {snippet}")
            else:
                formatted.append(f"- {title} (출처: {source})\n  {snippet}")
        return "\n".join(formatted) if formatted else "검색 결과가 없습니다."
    
    return Tool(
        name="web_search",
        func=run_with_source,
        description="실시간 러닝 관련 뉴스, 날씨, 장비, 대회 일정을 검색할 때 사용합니다. 결과는 제목+출처+링크+요약(snippet) 형태로 반환됩니다."
    )

# ✅ PDF 업로드 → 벡터DB → 검색 툴 생성
def load_pdf_files(uploaded_files):
    all_documents = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name

        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()
        all_documents.extend(documents)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(all_documents)

    vector = FAISS.from_documents(split_docs, OpenAIEmbeddings())
    retriever = vector.as_retriever()

    retriever_tool = create_retriever_tool(
        retriever,
        name="pdf_search",
        description="러닝 훈련, 영양, 부상 관리 정보를 PDF 문서에서 검색할 때 사용합니다."
    )
    return retriever_tool

# ✅ Agent 대화 실행
def chat_with_agent(user_input, agent_executor):
    result = agent_executor({"input": user_input})
    return result['output']

# ✅ 세션별 히스토리 관리
def get_session_history(session_ids):
    if session_ids not in st.session_state.session_history:
        st.session_state.session_history[session_ids] = ChatMessageHistory()
    return st.session_state.session_history[session_ids]

# ✅ 이전 메시지 출력
def print_messages():
    for msg in st.session_state["messages"]:
        st.chat_message(msg['role']).write(msg['content'])

# ✅ 메인 실행
def main():
    st.set_page_config(page_title="AI 런닝 코치 톡톡이", layout="wide", page_icon="🏃‍♂️")

    with st.container():
        st.image('./chatbot_logo.png', use_container_width=True)
        st.markdown('---')
        st.title("🏃‍♂️ 안녕하세요! AI 런닝 코치 톡톡이입니다 🏃‍♀️")
        st.write("훈련, 영양, 장비, 대회 준비까지 — 무엇이든 물어보세요!")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_history" not in st.session_state:
        st.session_state["session_history"] = {}

    # ✅ 사이드바 입력
    with st.sidebar:
        st.session_state["OPENAI_API"] = st.text_input("🔑 OPENAI API 키", placeholder="Enter Your API Key", type="password")
        st.session_state["SERPAPI_API"] = st.text_input("🔍 SERPAPI_API 키", placeholder="Enter Your API Key", type="password")
        st.markdown('---')
        st.write("📘 러닝 가이드 PDF를 업로드하면 맞춤형 조언을 드려요!")
        pdf_docs = st.file_uploader("러닝 관련 PDF 업로드", accept_multiple_files=True, key="pdf_uploader")

    # ✅ API 키 확인
    if st.session_state["OPENAI_API"] and st.session_state["SERPAPI_API"]:
        os.environ['OPENAI_API_KEY'] = st.session_state["OPENAI_API"]
        os.environ['SERPAPI_API_KEY'] = st.session_state["SERPAPI_API"]

        # 도구 정의
        tools = []
        if pdf_docs:
            pdf_search = load_pdf_files(pdf_docs)
            tools.append(pdf_search)
        tools.append(search_web())

        # ✅ LLM 설정
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)

        # ✅ 프롬프트 정의 (런닝 코치 톤)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system",
                "너는 친근한 러닝 전문 코치 'AI 런닝 코치 톡톡이'야 🏃‍♂️. "
                "항상 한국어로 대답하고, 러너의 질문에 러닝 지식과 코칭 조언을 섞어서 친절하게 답변해야 해. "
                "PDF 문서에서 훈련 계획, 영양, 러닝 자세, 부상 관리 정보를 검색할 때는 반드시 `pdf_search` 도구를 사용해. "
                "PDF에서 정보를 찾을 수 없다면 `web_search` 도구로 최신 러닝화, 대회 일정, 날씨 정보를 찾아야 해. "
                "질문에 '오늘', '현재', '지금', '최신' 같은 단어가 있으면 항상 `web_search`를 우선적으로 사용해야 해. "
                "답변에는 이모지와 코칭 톤(예: '좋아요!', '이 페이스라면 충분해요!')을 꼭 포함해. "
                "사용자의 실력을 추정해서 초보, 중급, 상급 러너별 맞춤 팁도 제공해줘."),
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )

        # ✅ Agent 생성
        agent = create_tool_calling_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        # ✅ 채팅 입력
        user_input = st.chat_input('러닝 관련 질문을 입력하세요! 🏃‍♂️')

        if user_input:
            session_id = "default_session"
            session_history = get_session_history(session_id)

            if session_history.messages:
                prev_msgs = [{"role": msg['role'], "content": msg['content']} for msg in session_history.messages]
                response = chat_with_agent(user_input + "\n\nPrevious Messages: " + str(prev_msgs), agent_executor)
            else:
                response = chat_with_agent(user_input, agent_executor)

            st.session_state["messages"].append({"role": "user", "content": user_input})
            st.session_state["messages"].append({"role": "assistant", "content": response})

            session_history.add_message({"role": "user", "content": user_input})
            session_history.add_message({"role": "assistant", "content": response})

        print_messages()

    else:
        st.warning("🔑 OpenAI API 키와 SerpAPI API 키를 입력하세요!")

if __name__ == "__main__":
    main()
