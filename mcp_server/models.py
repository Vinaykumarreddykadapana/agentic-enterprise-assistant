"""Structured results shared by every MCP tool."""

from typing import Any, Generic, TypeVar

from pydantic import BaseModel


Data = TypeVar("Data")


class ToolError(BaseModel):

    code: str

    message: str

    retryable: bool


class ToolResponse(BaseModel, Generic[Data]):

    ok: bool

    correlation_id: str

    data: Data | None = None

    error: ToolError | None = None


class TableInfo(BaseModel):

    name: str

    type: str

    description: str


class TableList(BaseModel):

    tables: list[TableInfo]


class ColumnInfo(BaseModel):

    name: str

    data_type: str

    nullable: bool

    note: str


class TableDescription(BaseModel):

    name: str

    description: str

    columns: list[ColumnInfo]


class QueryResult(BaseModel):

    sql: str

    columns: list[str]

    records: list[dict[str, Any]]

    row_count: int

    truncated: bool

    execution_seconds: float


class DocumentChunk(BaseModel):

    document_id: int

    document_name: str

    document_type: str

    chunk_index: int

    content: str


class DocumentMatch(DocumentChunk):

    # Cosine similarity: higher is closer, maximum 1.

    similarity: float


class DocumentMatches(BaseModel):

    documents: list[DocumentMatch]


class Provenance(BaseModel):

    model_version: str

    source: str

    predicted_at: str


class ContractCount(BaseModel):

    contract: str

    customers: int


class CustomerProbability(BaseModel):

    customer_id: str

    contract: str

    churn_probability: float


class ChurnRiskSummary(Provenance):

    current_customers: int

    high_risk_customers: int

    medium_risk_customers: int

    low_risk_customers: int

    high_risk_threshold: float

    medium_risk_threshold: float

    high_risk_by_contract: list[ContractCount]

    highest_risk: list[CustomerProbability]


class CustomerRisk(Provenance):

    customer_id: str

    churn_probability: float

    risk_level: str


class Sentiment(BaseModel):

    sentiment: str

    confidence: float

    source: str

    model: str
