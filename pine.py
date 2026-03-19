import os
from typing import Optional
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI

load_dotenv()


class PineconeClient:
    """
    Клиент для работы с векторной базой данных Pinecone.

    Поддерживает операции: создание индекса, запись, чтение,
    поиск по схожести и удаление векторов.
    """

    def __init__(self, index_name: str, dimension: int = 1536, metric: str = "cosine"):
        """
        Инициализация клиента и подключение к индексу Pinecone.

        Args:
            index_name (str): Название индекса в Pinecone.
            dimension (int): Размерность векторов (по умолчанию 1536 для text-embedding-3-small).
            metric (str): Метрика расстояния — "cosine", "euclidean" или "dotproduct".

        Raises:
            ValueError: Если PINECONE_API_KEY не задан в переменных окружения.
        """
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY не найден в переменных окружения.")

        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric

        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if index_name not in existing_indexes:
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        self.index = self.pc.Index(index_name)

    def upsert(self, vectors: list[dict]) -> dict:
        """
        Записывает или обновляет векторы в индексе.

        Args:
            vectors (list[dict]): Список словарей с полями:
                - "id" (str): Уникальный идентификатор вектора.
                - "values" (list[float]): Числовой вектор.
                - "metadata" (dict, optional): Произвольные метаданные.

        Returns:
            dict: Ответ Pinecone с полем "upserted_count" — количество записанных векторов.

        Example:
            >>> client.upsert([
            ...     {"id": "vec1", "values": [0.1, 0.2, ...], "metadata": {"text": "hello"}}
            ... ])
        """
        return self.index.upsert(vectors=vectors)

    def fetch(self, ids: list[str]) -> dict:
        """
        Читает векторы по их идентификаторам.

        Args:
            ids (list[str]): Список идентификаторов векторов для получения.

        Returns:
            dict: Словарь с полем "vectors", где ключи — id, значения — объекты вектора
                  с полями "id", "values" и "metadata".

        Example:
            >>> result = client.fetch(["vec1", "vec2"])
            >>> print(result["vectors"]["vec1"]["metadata"])
        """
        return self.index.fetch(ids=ids)

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        filter: Optional[dict] = None,
        include_metadata: bool = True,
    ) -> list[dict]:
        """
        Выполняет поиск ближайших векторов по схожести.

        Args:
            vector (list[float]): Вектор запроса.
            top_k (int): Количество возвращаемых ближайших результатов (по умолчанию 5).
            filter (dict, optional): Фильтр по метаданным в формате Pinecone filter syntax.
                Пример: {"category": {"$eq": "news"}}
            include_metadata (bool): Включать ли метаданные в ответ (по умолчанию True).

        Returns:
            list[dict]: Список совпадений, каждое с полями:
                - "id" (str): Идентификатор вектора.
                - "score" (float): Оценка схожести.
                - "metadata" (dict): Метаданные (если include_metadata=True).

        Example:
            >>> matches = client.query(vector=[0.1, 0.2, ...], top_k=3)
            >>> for m in matches:
            ...     print(m["id"], m["score"])
        """
        response = self.index.query(
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=include_metadata,
        )
        return response.get("matches", [])

    def search(
        self,
        text: str,
        top_k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[dict]:
        """
        Выполняет семантический поиск по тексту запроса.

        Преобразует текст в вектор с помощью модели text-embedding-3-small
        через OpenAI API, затем ищет ближайшие векторы в индексе Pinecone.

        Args:
            text (str): Текстовый запрос на естественном языке.
            top_k (int): Количество возвращаемых ближайших результатов (по умолчанию 5).
            filter (dict, optional): Фильтр по метаданным в формате Pinecone filter syntax.
                Пример: {"brand": {"$eq": "Zara"}}

        Returns:
            list[dict]: Список совпадений, каждое с полями:
                - "id" (str): Идентификатор вектора.
                - "score" (float): Оценка схожести (0.0–1.0 для cosine).
                - "metadata" (dict): Метаданные, включая исходный текст фразы.

        Raises:
            ValueError: Если OPENAI_API_KEY не задан в переменных окружения.

        Example:
            >>> matches = client.search("экологичная мода", top_k=3)
            >>> for m in matches:
            ...     print(m["score"], m["metadata"]["text"])
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY не найден в переменных окружения.")

        openai_client = OpenAI(
            base_url="https://api.proxyapi.ru/openai/v1",
            api_key=api_key,
        )
        response = openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-small",
        )
        query_vector = response.data[0].embedding

        return self.query(vector=query_vector, top_k=top_k, filter=filter)

    def delete(self, ids: list[str]) -> dict:
        """
        Удаляет векторы по их идентификаторам.

        Args:
            ids (list[str]): Список идентификаторов векторов для удаления.

        Returns:
            dict: Пустой словарь при успешном удалении (Pinecone возвращает {}).

        Example:
            >>> client.delete(["vec1", "vec2"])
        """
        return self.index.delete(ids=ids)

    def delete_all(self) -> dict:
        """
        Удаляет все векторы из индекса (очищает namespace по умолчанию).

        Returns:
            dict: Пустой словарь при успешном выполнении.
        """
        return self.index.delete(delete_all=True)

    def describe(self) -> dict:
        """
        Возвращает статистику индекса.

        Returns:
            dict: Статистика с полями:
                - "dimension" (int): Размерность векторов.
                - "index_fullness" (float): Заполненность индекса (0.0–1.0).
                - "total_vector_count" (int): Общее количество векторов.
                - "namespaces" (dict): Статистика по namespace'ам.
        """
        return self.index.describe_index_stats()


if __name__ == "__main__":
    INDEX_NAME = "test-index"
    DIMENSION = 1536

    print(f"Подключение к индексу '{INDEX_NAME}'...")
    client = PineconeClient(index_name=INDEX_NAME, dimension=DIMENSION)

    existing = [idx.name for idx in client.pc.list_indexes()]
    if INDEX_NAME in existing:
        print(f"Создан новый индекс: {INDEX_NAME}")
    else:
        print(f"Подключено к существующему индексу: {INDEX_NAME}")

    sample_vectors = [
        {"id": "vec1", "values": [0.1] * DIMENSION, "metadata": {"text": "первый вектор"}},
        {"id": "vec2", "values": [0.2] * DIMENSION, "metadata": {"text": "второй вектор"}},
    ]
    upsert_result = client.upsert(sample_vectors)
    print(f"Успешно записано {len(sample_vectors)} векторов: {{'upserted_count': {upsert_result.upserted_count}, 'status': 'success'}}")

    fetch_result = client.fetch(["vec1", "vec2"])
    found = len(fetch_result.get("vectors", {}))
    print(f"Найдено записей: {found}")

    query_result = client.query(vector=[0.15] * DIMENSION, top_k=2)
    print(f"Найдено {len(query_result)} похожих векторов:")
    for match in query_result:
        print(f"  id={match['id']}, score={round(match['score'], 4)}")

    stats = client.describe()
    print(f"Статистика индекса: {{'total_vector_count': {stats.total_vector_count}, 'dimension': {stats.dimension}, 'index_fullness': {stats.index_fullness}}}")
