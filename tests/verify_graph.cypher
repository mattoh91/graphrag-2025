// ========================================
// GraphRAG Graph Verification Script
// Run after ingestion to verify data
// ========================================

// --- Node Counts ---
MATCH (d:Document) RETURN 'Document' AS label, count(d) AS count
UNION ALL
MATCH (c:Chunk) RETURN 'Chunk' AS label, count(c) AS count
UNION ALL
MATCH (e:Entity) RETURN 'Entity' AS label, count(e) AS count
UNION ALL
MATCH (t:Table) RETURN 'Table' AS label, count(t) AS count
UNION ALL
MATCH (i:Image) RETURN 'Image' AS label, count(i) AS count;

// --- Relationship Counts ---
MATCH ()-[r:HAS_CHUNK]->() RETURN 'HAS_CHUNK' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:HAS_TABLE]->() RETURN 'HAS_TABLE' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:HAS_IMAGE]->() RETURN 'HAS_IMAGE' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:MENTIONS]->() RETURN 'MENTIONS' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:NEXT]->() RETURN 'NEXT' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:REPORTS_TO]->() RETURN 'REPORTS_TO' AS type, count(r) AS count
UNION ALL
MATCH ()-[r:WORKS_ON]->() RETURN 'WORKS_ON' AS type, count(r) AS count;

// --- Index Verification ---
SHOW INDEXES YIELD name, type, labelsOrTypes
RETURN name, type, labelsOrTypes;

// --- Data Quality Checks ---
MATCH (c:Chunk) WHERE c.embedding IS NOT NULL RETURN 'Chunks with embeddings' AS check, count(c) AS count;
MATCH (d:Document) WHERE d.name IS NOT NULL RETURN 'Documents with names' AS check, count(d) AS count;

// --- Entity Types Distribution ---
MATCH (e:Entity) RETURN e.type AS type, count(e) AS count ORDER BY count DESC LIMIT 10;

// --- Sample Documents ---
MATCH (d:Document) RETURN d.name AS document, d.type AS type LIMIT 10;

// --- Sample Entities ---
MATCH (e:Entity) RETURN e.name AS name, e.type AS type LIMIT 10;
