# Database — NoSQL (1): Document Databases and MongoDB Query Language

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-02 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, NoSQL data-model taxonomy, MongoDB/BSON architecture reference, full MQL operator catalog, and three executable Python notebooks.

---

## Overview

Relational Database Management Systems (RDBMS) model data as normalized, fixed-schema tables linked by foreign keys and queried with SQL. While relational systems excel at transactional integrity and structured tabular joins, modern AI and web workloads frequently generate **semi-structured, nested, polymorphic, or rapidly evolving data**—such as JSON API payloads, user activity logs, product catalogs with heterogeneous attributes, document corpora for Retrieval-Augmented Generation (RAG), and social/knowledge graphs. Splitting a deeply nested JSON object across five normalized tables only to reassemble it on every read introduces schema-migration friction and join overhead.

This session introduces **NoSQL databases** and provides a deep, hands-on foundation in **MongoDB** and the **MongoDB Query Language (MQL)**:

1. **Database Foundations & NoSQL Motivation:** Distinguishing data, database components, and DBMS architectures; understanding why "NoSQL" means *Not Only SQL* (non-tabular storage rather than anti-SQL).
2. **NoSQL Taxonomy:** Comparing **Key-Value Stores**, **Graph Databases**, and **Document Databases** (alongside wide-column and multi-model systems) in data representation, access patterns, and industry adoption.
3. **MongoDB & BSON Document Model:** Organizing data into Databases $\rightarrow$ Collections $\rightarrow$ Documents; JSON/BSON encoding, the mandatory `_id` primary key (`ObjectId`), BSON data types, nested subdocuments, arrays, and polymorphic schemas.
4. **MongoDB Ecosystem & Tooling:** Working with MongoDB Atlas, `mongosh` (MongoDB Shell), MongoDB Database Tools (`mongoimport` / `mongoexport`), MongoDB Compass, and Python drivers—plus a zero-dependency local MQL runner included in the notebooks.
5. **MongoDB Query Language (MQL):** Mastering CRUD (`insertOne`, `insertMany`, `findOne`, `find`, `updateOne`, `updateMany`, `deleteOne`, `deleteMany`), comparison/logical/$expr/element/array operators, projections, cursor chaining (`sort`, `skip`, `limit`, `countDocuments`), dot-notation traversal, and atomic update operators (`$set`, `$unset`, `$rename`, `$inc`, `$push`).

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain the five core components of a database system and contrast relational **RDBMS (SQL)** schemas against **NoSQL** non-tabular storage models.
- Classify a workload into **Key-Value**, **Graph**, or **Document** database models based on query patterns and structural relationships.
- Design flexible, polymorphic **MongoDB documents** using nested subdocuments, typed arrays, and valid `_id` identifiers (understanding why array `_id` values are rejected).
- Map JSON values to underlying **BSON data types** (Double, String, Object, Array, ObjectId, Boolean, Date, Null, Int32/Int64) and filter heterogeneous fields safely using `$exists` and `$type`.
- Write accurate **MQL queries** combining comparison (`$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`), logical (`$and`, `$or`, `$nor`, `$not`), and field-comparison (`$expr`) operators—avoiding the duplicate-key overwrite pitfall.
- Traverse embedded documents with **dot notation**, query arrays precisely with `$all`, `$size`, and `$elemMatch`, shape output with **projections** and **cursor modifiers**, and mutate documents atomically using `$set`, `$unset`, `$rename`, `$inc`, and `$push`.

---

## 1. Introduction to Databases and NoSQL

### 1.1 Data, Databases, and Database Management Systems (DBMS)

- **Data:** Raw facts and information represented as numbers, text, timestamps, arrays, or media references (for example, `name: "Alice"`, `age: 20`, `image: "https://..."`).
- **Database:** An organized collection of structured or semi-structured information designed to be accessed, stored, retrieved, administered, and updated efficiently.
- **Database Management System (DBMS):** The software layer that sits between users/applications and raw storage files to manage concurrency, persistence, indexing, access control, and query execution.

Every operational database environment relies on five interacting components:

```mermaid
flowchart LR
    DB["Database System"] --> HW["Hardware<br/>Servers, disks, memory, network I/O"]
    DB --> SW["Software (DBMS)<br/>Engine managing storage, locks, queries"]
    DB --> DA["Data<br/>Stored records, indexes, metadata"]
    DB --> PR["Procedures<br/>Backup, recovery, governance rules"]
    DB --> AL["Access Language<br/>SQL, MQL, Cypher, API commands"]
```

| Component | Role in a Database System | Concrete Example |
| :--- | :--- | :--- |
| **Hardware** | Physical or cloud equipment for storing, sorting, and transferring electronic data | SSD storage volumes, RAM buffer pools, cluster nodes |
| **Software (DBMS)** | Management and control programs governing the entire database lifecycle | PostgreSQL, MySQL, MongoDB Server, Redis |
| **Data** | All information collected, indexed, and accessed by the DBMS | Tables, JSON/BSON documents, graph nodes/edges |
| **Procedures** | Operational instructions and policies governing users and administrators | Schema governance, backup schedules, access policies |
| **Access Language** | Formal command syntax used to read, write, filter, and transform data | SQL (`SELECT`), MQL (`db.col.find()`), Cypher |

### 1.2 Relational (SQL) vs. Non-Relational (NoSQL)

In a **Relational Database Management System (RDBMS)**, data is normalized into rigid two-dimensional tables of rows and columns. Consider tracking students, subjects, and grades:

```text
Student                          Subject                        Mark
+-----------+-------------+      +-----------+------------------+  +-----------+-----------+------+
| studentID | studentName |      | subjectID | subjectName      |  | studentID | subjectID | mark |
+-----------+-------------+      +-----------+------------------+  +-----------+-----------+------+
| 1         | Anh         |      | S1        | Machine Learning |  | 1         | S1        | 3.0  |
| 2         | Thai        |      | S2        | Deep Learning    |  | 2         | S2        | 3.0  |
+-----------+-------------+      +-----------+------------------+  +-----------+-----------+------+
```

Querying a student's complete profile requires joining `Student`, `Mark`, and `Subject` on `studentID` and `subjectID`.

**NoSQL** stands for **No Relational**, **No RDBMS**, or—most accurately in modern architecture—**Not Only SQL**. Instead of enforcing a single rigid tabular schema upfront, NoSQL stores data in non-tabular formats (such as key-value pairs, self-contained documents, or property graphs):

```json
{
  "studentID": 1,
  "studentName": "Anh",
  "marks": [
    { "subjectID": "S1", "subjectName": "Machine Learning", "mark": 3.0 }
  ]
}
```

| Dimension | Relational (SQL / RDBMS) | Document NoSQL (e.g., MongoDB) |
| :--- | :--- | :--- |
| **Data Model** | Normalized tables, rows, columns | Collections of self-contained JSON/BSON documents |
| **Schema** | Fixed upfront (`CREATE TABLE` DDL); schema-on-write | Dynamic / polymorphic; optional schema validation |
| **Relationships** | Foreign keys + runtime `JOIN`s | Embedded subdocuments/arrays or manual references |
| **Scaling Pattern** | Primarily vertical (scale-up), though sharding is possible | Designed for horizontal sharding across commodity nodes |
| **Best Fit** | Strict multi-table ACID accounting, normalized OLTP | Nested API payloads, catalogs, content, logs, RAG chunks |

---

## 2. Taxonomy of NoSQL Database Models

NoSQL is an umbrella covering four major data-model families (with **Key-Value**, **Graph**, and **Document** forming the three core pillars covered in this session, alongside **Wide-Column** and multi-model engines):

```mermaid
flowchart TD
    NOSQL["NoSQL Databases"] --> KV["1. Key-Value Store<br/>Hash map: key -> opaque value<br/>e.g., Redis, DynamoDB"]
    NOSQL --> GR["2. Graph Database<br/>Nodes, directed edges, attributes<br/>e.g., Neo4j, Memgraph"]
    NOSQL --> DOC["3. Document Database<br/>Structured JSON/BSON/XML documents<br/>e.g., MongoDB, Couchbase"]
    NOSQL --> MORE["4. Wide-Column & Multi-Model<br/>Column families, time-series, vector<br/>e.g., Cassandra, Cosmos DB"]
```

### 2.1 Key-Value Store Databases

A **Key-Value Store** operates like a distributed hash table (dictionary/map). Every lookup, insert, or delete occurs directly through a unique **primary key**, returning an opaque value (a scalar string, serialized JSON blob, or binary payload):

| Key | Value |
| :--- | :--- |
| `1` | `{"name": "Thai", "age": 20}` |
| `2` | `{"name": "Anh", "image": "https://example.com/avatar.png"}` |
| `3` | `"2023-06-06"` |

- **Strengths:** Sub-millisecond $O(1)$-style point lookups, trivial horizontal partitioning by key hash, ideal for session caches, rate limiters, feature flags, and shopping carts.
- **Limitations:** Poor support for secondary-field filtering or range queries over values without maintaining external indexes.
- **Representative Systems (DB-Engines Key-Value Ranking):** Redis, Amazon DynamoDB (multi-model), Microsoft Azure Cosmos DB (multi-model), Memcached, etcd, Hazelcast, Ehcache, Aerospike, Riak KV, Apache Ignite.

### 2.2 Graph Databases

A **Graph Database** stores entities as **nodes (vertices)** and relationships as directed **edges**, where both nodes and edges carry arbitrary key-value **attributes** (the labeled property graph model):

```mermaid
flowchart LR
    T["Person<br/>name: Thai"] -->|Is_Friend_With| A["Person<br/>name: Anh"]
    T -->|Located_In| NA["Location<br/>name: Nghe An"]
    A -->|Likes| AI["Topic<br/>name: AI"]
```

- **Strengths:** Multi-hop traversal ("friends of friends who like AI and live in the same province") executes via pointer-like adjacency lookups in near-constant time per hop rather than expensive recursive SQL `JOIN`s.
- **Use Cases:** Fraud rings, recommendation engines, social networks, supply-chain dependency graphs, and Knowledge Graph RAG.
- **Representative Systems (DB-Engines Graph Ranking):** Neo4j, Microsoft Azure Cosmos DB, Virtuoso, ArangoDB, OrientDB, Amazon Neptune, JanusGraph, Memgraph, NebulaGraph, GraphDB.

### 2.3 Document Databases

A **Document Database** encodes records as self-describing, loosely structured **documents**—typically **JSON**, **BSON** (Binary JSON), or **XML**—addressed by a unique key (`_id`). Unlike a pure key-value store, the database engine parses and indexes the internal fields of each document, allowing rich queries, partial updates, and secondary indexes without splitting a logical entity across multiple tables.

- **Strengths:** Natural 1-to-1 mapping to Python dictionaries and REST/JSON APIs; embeds one-to-few nested arrays and objects to achieve single-read locality.
- **Representative Systems (DB-Engines Document Store Ranking):** **MongoDB** (#1 by a wide margin), Amazon DynamoDB, Databricks (multi-model), Microsoft Azure Cosmos DB, Couchbase, Firebase Realtime Database, CouchDB, Google Cloud Firestore, MarkLogic, Realm.

---

## 3. Introduction to MongoDB and the Document Model

### 3.1 Hierarchy: Database $\rightarrow$ Collection $\rightarrow$ Document

MongoDB maps relational terminology cleanly to a document-oriented hierarchy:

```mermaid
flowchart LR
    INST["MongoDB Instance / Cluster"] --> DB1["Database (e.g., university)"]
    DB1 --> C1["Collection: students"]
    DB1 --> C2["Collection: grades"]
    C1 --> D1["Document 1: {_id: 1, name: 'Thai', age: 20}"]
    C1 --> D2["Document 2: {_id: 2, name: 'Anh', likes: ['sport', 'music']}"]
```

| Relational Concept | MongoDB Equivalent | Notes |
| :--- | :--- | :--- |
| Database / Schema | **Database** | Logical namespace holding collections |
| Table | **Collection** | Group of documents; does not enforce a uniform column set by default |
| Row / Tuple | **Document** | JSON/BSON object (`{field: value, ...}`) |
| Column | **Field** | Key-value pair inside a document |
| Primary Key | **`_id` field** | Mandatory unique identifier per document within a collection |
| Foreign Key `JOIN` | **Embedded Document / Array** (or `$lookup`) | Denormalization is idiomatic when child data is bounded and read together |

### 3.2 Documents, `_id`, and BSON Data Types

Every MongoDB document is written in JSON syntax in the shell and stored internally in **BSON (Binary JSON)**, which adds explicit type headers, length prefixes for fast traversal, and richer types (such as `Date`, `ObjectId`, `Int32`, `Int64`, `Decimal128`, and `BinData`).

```json
{
  "_id": 1,
  "name": "Thai",
  "age": 20,
  "mark": 3.0,
  "phone": ["0123", "1235"],
  "dateOfBirth": "1997-07-10T00:00:00Z",
  "address": {
    "city": "Ha Noi",
    "postcode": "100"
  }
}
```

Key structural rules of MongoDB documents:

1. **Mandatory Unique `_id`:** Every document must contain an `_id` field that is unique within its collection. If omitted during insertion, MongoDB automatically generates a 12-byte **`ObjectId`** (4-byte Unix timestamp + 5-byte random process/machine value + 3-byte incrementing counter). `_id` can be an integer, string, `ObjectId`, or even a subdocument—**but `_id` can never be an array**.
2. **Nested (Embedded) Documents:** Field values can themselves be full documents (e.g., `"address": {"city": "Ha Noi", "postcode": "100"}`), keeping related attributes co-located on disk.
3. **Arrays:** Fields can store ordered lists of scalars, nested documents, or even mixed types (e.g., `[{"best": "sport"}, "music"]`).
4. **Polymorphic Collections:** Documents inside the same collection do not require identical schemas. One student document can omit `"phone"` while another includes `"phone": "01234"` without executing an `ALTER TABLE` migration.

Common BSON types and their numeric `$type` codes (used in Section 5.8):

| BSON Type Name | Alias | Type Number | Example Value |
| :--- | :--- | :---: | :--- |
| Double (64-bit float) | `"double"` | `1` | `90.826`, `3.0` |
| String (UTF-8) | `"string"` | `2` | `"Thai"` |
| Embedded Document | `"object"` | `3` | `{"city": "Ha Noi"}` |
| Array | `"array"` | `4` | `["sport", "music"]` |
| ObjectId (12-byte ID) | `"objectId"` | `7` | `ObjectId("648ac9b8e8e2f0e1259e9797")` |
| Boolean | `"bool"` | `8` | `true`, `false` |
| UTC Datetime | `"date"` | `9` | `ISODate("1997-07-10T00:00:00Z")` |
| Null | `"null"` | `10` | `null` |
| 32-bit / 64-bit Integer | `"int"` / `"long"` | `16` / `18` | `20`, `100000` |

### 3.3 The MongoDB Ecosystem

| Layer | Components | Purpose |
| :--- | :--- | :--- |
| **Database Runtimes** | **Community Edition**, **Enterprise Edition**, **MongoDB Atlas** | Self-hosted open/commercial servers and fully managed multi-cloud DBaaS |
| **CLI & Data Tools** | **`mongosh`** (MongoDB Shell), **`mongoimport`**, **`mongoexport`** | Interactive JavaScript shell for MQL queries and bulk JSON/CSV ETL |
| **GUI & Analytics** | **MongoDB Compass**, **BI Connectors** | Visual schema explorer, query builder, index analyzer, and SQL BI bridge |
| **Application Drivers** | **PyMongo**, Motor, Node.js, Java, Go, Rust drivers | Language-native BSON serialization and connection pooling |

---

## 4. Installation, Atlas Workflow, and Local Execution

### 4.1 Cloud Setup with MongoDB Atlas (4 Steps)

1. **Create an Atlas Account:** Sign up at [MongoDB Atlas](https://www.mongodb.com/try) and select a project.
2. **Deploy a Shared Cluster:** Provision an `M0` free-tier cluster in your preferred cloud region.
3. **Create a Database User:** Configure a username and password (SCRAM authentication) with read/write privileges.
4. **Configure IP Access List:** Whitelist your client IP address (or `0.0.0.0/0` strictly for temporary classroom labs) to permit TLS connections.

### 4.2 Local Clients (`mongosh`, Database Tools, and Compass)

- **MongoDB Shell (`mongosh`):** Connect to a cluster via SRV URI:
  ```bash
  mongosh "mongodb+srv://<username>:<password>@cluster0.example.mongodb.net/test_db"
  ```
- **MongoDB Database Tools:** Install `mongoimport` and `mongoexport` for bulk JSON/CSV loading and backups.
- **MongoDB Compass:** Paste the same `mongodb+srv://` connection string (or `mongodb://localhost:27017`) into Compass for visual document browsing, query testing, and aggregation pipeline previews.

> [!NOTE]
> **Self-Contained Python Execution in This Repository:** Because learners may not have a live MongoDB server or Atlas cluster during offline study, the accompanying notebooks in `notebooks/` include a lightweight pure-Python MQL execution engine operating directly on the JSON collections in `data/`. Every query follows standard MongoDB operator semantics.

---

## 5. Mongo Query Language (MQL) — Complete Reference

### 5.1 Database and Collection Lifecycle

In `mongosh`, databases and collections are created lazily on first write, or explicitly via administrative commands:

```javascript
show dbs                               // List non-empty databases
use university                         // Switch to (or prepare) a database
db.dropDatabase()                      // Delete the active database

show collections                       // List collections in current database
db.createCollection("students")        // Explicitly create a collection
db.students.drop()                     // Delete a collection and its indexes
```

### 5.2 Inserting Documents (`insertOne`, `insertMany`, `insert`)

Modern MongoDB drivers and `mongosh` prefer `insertOne(doc)` and `insertMany([doc1, doc2, ...])` (legacy `db.collection.insert(...)` accepts either a single document or an array):

```javascript
// Single document insert (auto-generates ObjectId for _id)
db.student.insertOne({ "name": "Thai" })

// Bulk insert of heterogeneous documents
db.student.insertMany([
  { "name": "Thai" },
  { "age": 20 }
])
```

Resulting documents stored in `student`:

```json
[
  { "_id": "ObjectId('648ac9b8e8e2f0e1259e9797')", "name": "Thai" },
  { "_id": "ObjectId('648acbb9e8e2f0e1259e9799')", "age": 20 }
]
```

#### Worked Syntax Check 1: Valid `_id` and Document Syntax

Which of the following `insert` statements are valid in MongoDB?

| Candidate | Statement | Valid? | Explanation |
| :---: | :--- | :---: | :--- |
| **A** | `db.student.insert({"_id": 100, "name": "Thai"})` | Yes | Integer `100` is a valid unique `_id` |
| **B** | `db.student.insert({"_id": "Thai", "name": "Thai"})` | Yes | String `"Thai"` is a valid unique `_id` |
| **C** | `db.student.insert({"_id": "Thai"; "name": "Thai"})` | No | Syntax error: `;` used instead of `,` between fields |
| **D** | `db.student.insert({"_id": ["Thai"], "name": "Thai"})` | No | Semantic error: `_id` **cannot be an array** in MongoDB |

#### Worked Syntax Check 2: Arrays and Nested Objects

| Candidate | Statement | Valid? | Explanation |
| :---: | :--- | :---: | :--- |
| **A** | `db.student.insert({"name": "Anh", "likes": ["sport", "music"]})` | Yes | Homogeneous string array |
| **B** | `db.student.insert({"name": "Anh", "address": {"city": "Ha Noi", "code": 100}})` | Yes | Embedded subdocument |
| **C** | `db.student.insert({"name": "Anh", "likes": [{"best": "sport"}, "music"]})` | Yes | MongoDB arrays allow mixed element types (object + string) |

### 5.3 Bulk Import and Export (`mongoexport` / `mongoimport`)

```bash
# Export a collection to JSON
mongoexport \
  --uri="mongodb+srv://user:<password>@cluster0.example.mongodb.net/test_db" \
  --collection=student \
  --out=student.json

# Import a JSON dataset into a collection
mongoimport \
  --uri="mongodb+srv://user:<password>@cluster0.example.mongodb.net/sample" \
  --collection=companies \
  --file=companies.json
```

### 5.4 Querying Documents (`findOne` and `find`)

- `db.collection.findOne(query, projection)` returns the **first matching document** (or `null` if none match).
- `db.collection.find(query, projection)` returns a **cursor** over **all matching documents**. An empty filter `{}` matches every document in the collection.

```javascript
db.student.findOne()                             // First document in collection
db.student.findOne({ "name": "Anh" })            // First student named "Anh"
db.student.find()                                // All documents
db.student.find({ "name": "Anh", "age": 20 })    // Implicit AND: name == "Anh" AND age == 20
```

**Worked Example (`inspections`):** Find inspections where `result` is `"Violation Issued"` and `sector` is `"Home Improvement Contractor - 100"`:

```javascript
db.inspections.find({
  "result": "Violation Issued",
  "sector": "Home Improvement Contractor - 100"
})
```

> [!WARNING]
> Always verify exact collection names and field spelling—in schemaless collections, querying `db.student` instead of `db.inspections` or misspelling `"Contractor"` silently returns 0 documents instead of throwing a column-not-found error!

### 5.5 Comparison Operators

In MQL, query operators begin with `$` and follow the pattern `{ <field>: { <$operator>: <value> } }`:

| Operator | Meaning | Example | SQL Equivalent |
| :--- | :--- | :--- | :--- |
| `$eq` | Equal to | `{"salary": {$eq: 50000}}` | `salary = 50000` |
| `$ne` | Not equal to | `{"salary": {$ne: 50000}}` | `salary <> 50000` (includes missing/`null`) |
| `$lt` | Less than | `{"salary": {$lt: 50000}}` | `salary < 50000` |
| `$lte` | Less than or equal | `{"salary": {$lte: 50000}}` | `salary <= 50000` |
| `$gt` | Greater than | `{"salary": {$gt: 50000}}` | `salary > 50000` |
| `$gte` | Greater than or equal | `{"salary": {$gte: 50000}}` | `salary >= 50000` |
| `$in` | Matches any value in array | `{"salary": {$in: [40000, 50000]}}` | `salary IN (40000, 50000)` |
| `$nin` | Matches no value in array | `{"salary": {$nin: [40000, 50000]}}` | `salary NOT IN (40000, 50000)` |

### 5.6 Logical Operators (`$and`, `$or`, `$nor`, `$not`)

| Operator | Syntax | Semantics |
| :--- | :--- | :--- |
| **`$and`** | `{$and: [<expr1>, <expr2>, ...]}` | Matches documents satisfying **all** sub-expressions |
| **`$or`** | `{$or: [<expr1>, <expr2>, ...]}` | Matches documents satisfying **at least one** sub-expression |
| **`$nor`** | `{$nor: [<expr1>, <expr2>, ...]}` | Matches documents that **fail all** sub-expressions |
| **`$not`** | `{<field>: {$not: <operator-expr>}}` | Inverts a field-level operator expression (also matches docs where the field is absent) |

**Example (`trips`):** Find trips with `tripduration > 400` and `birth year > 1988`:

```javascript
// Explicit $and
db.trips.find({
  $and: [
    { "tripduration": { $gt: 400 } },
    { "birth year": { $gt: 1988 } }
  ]
})

// Implicit AND (valid because the field keys are distinct)
db.trips.find({
  "tripduration": { $gt: 400 },
  "birth year": { $gt: 1988 }
})
```

#### Two Subtle Logical Equivalences

1. **`$ne` vs. `$not` + `$eq`:**
   ```javascript
   db.trips.find({ "usertype": { $ne: "Subscriber" } })
   db.trips.find({ "usertype": { $not: { $eq: "Subscriber" } } })
   ```
   These two queries **are equivalent**—both select documents where `usertype` is anything other than `"Subscriber"`, including documents where `usertype` is `null` or missing.

2. **The Duplicate-Key Overwrite Trap:**
   Suppose you want `300 < tripduration < 400`. Compare:
   - **A (Valid):** `{$and: [{"tripduration": {$lt: 400}}, {"tripduration": {$gt: 300}}]}`
   - **B (BUG!):** `{"tripduration": {$lt: 400}, "tripduration": {$gt: 300}}`
   - **C (Valid):** `{"tripduration": {$lt: 400, $gt: 300}}`

   Queries **A** and **C** are equivalent. Query **B** has a **duplicate key** (`"tripduration"`) in the same object literal; the parser overwrites the first entry with the second, evaluating solely as `{"tripduration": {$gt: 300}}`! Whenever multiple conditions target the **same field**, combine operators inside one nested subdocument (`C`) or use explicit `$and` (`A`).

### 5.7 Aggregation Expressions in Queries (`$expr`)

Standard query predicates compare a field against a **constant literal** (`{field: {$gt: 400}}`). The **`$expr`** operator enables **aggregation expression evaluation inside `find()`**, allowing **field-to-field comparisons within the same document** and computed predicates:

```javascript
// Syntax: {$expr: {<agg_operator>: [<arg1>, <arg2>]}}
// Note: "$" before a string literal denotes a field path ("$tripduration")

// Constant comparison via $expr
db.trips.find({ $expr: { $gt: ["$tripduration", 400] } })

// Field-to-field comparison: routes where origin and destination airport match
db.routes.find({
  $expr: { $eq: ["$src_airport", "$dst_airport"] }
})
```

### 5.8 Element Operators (`$exists` and `$type`)

Because collections are polymorphic, two documents may differ in which fields exist or what BSON types those fields hold:

```javascript
// Documents where both "ipo" and "funding_rounds" fields are present
db.companies.find({
  "ipo": { $exists: true },
  "funding_rounds": { $exists: true }
})

// Documents where "homepage_url" is stored as a BSON String (type 2)
db.companies.find({ "homepage_url": { $type: 2 } })

// Multiple allowed BSON types (Double = 1, Int32 = 16)
db.companies.find({ "number_of_employees": { $type: [1, 16] } })

// Trips where either start or end station name is explicitly null (BSON type 10)
db.trips.find({
  $or: [
    { "start station name": { $type: 10 } },
    { "end station name": { $type: 10 } }
  ]
})
```

### 5.9 Cursor Methods (`sort`, `skip`, `limit`, `count` / `size`)

`find()` returns a **cursor** whose methods chain cleanly before results are materialized:

| Method | Behavior | Notes |
| :--- | :--- | :--- |
| `.sort({field: dir})` | Sorts results (`1` = ascending, `-1` = descending) | Executed server-side before `skip`/`limit` |
| `.skip(n)` | Skips the first $n$ documents | Used with `.limit()` for pagination: page $p$ skips $(p - 1) \times \text{page\_size}$ |
| `.limit(k)` | Caps output at $k$ documents | Prevents large memory transfers |
| `.count()` / `.countDocuments()` | Counts matching documents | Legacy `.count()` ignores `skip`/`limit` unless `applySkipLimit: true`; `.size()` respects them |

```javascript
// Sort all trips by duration ascending
db.trips.find().sort({ "tripduration": 1 })
```

### 5.10 Projections

Pass a second object to `find(query, projection)` to control which fields are returned (`1` = include, `0` = exclude):

```javascript
// Return only student_id, class_id (and _id by default)
db.grades.find({}, { "student_id": 1, "class_id": 1 })

// Top 10 largest companies by employee count, projecting ONLY name and number_of_employees
db.companies.find(
  {},
  { "name": 1, "number_of_employees": 1, "_id": 0 }
).sort({ "number_of_employees": -1 }).limit(10)

// Count companies with more than 100,000 employees
db.companies.countDocuments({ "number_of_employees": { $gt: 100000 } })
```

> [!TIP]
> You cannot mix inclusion (`1`) and exclusion (`0`) in the same projection **except** for explicitly suppressing `_id` (`"_id": 0`), because `_id` is included by default.

### 5.11 Querying Embedded Documents (Dot Notation)

Access nested fields inside subdocuments by joining keys with a dot inside a quoted string:

```javascript
// Sample document:
// { business_name: "ATLIXCO DELI GROCERY INC.", address: { city: "RIDGEWOOD", zip: 11385, street: "MENAHAN ST" } }

db.inspections.find({ "address.zip": 11385 })
```

### 5.12 Querying Arrays (`$all`, `$size`, `$elemMatch`)

| Operator | Syntax | Semantics |
| :--- | :--- | :--- |
| **`$all`** | `{field: {$all: [v1, v2, ...]}}` | Array contains **all** listed values (order does not matter) |
| **`$size`** | `{field: {$size: n}}` | Array has **exact** length $n$ |
| **`$elemMatch`** | `{field: {$elemMatch: {<query1>, <query2>, ...}}}` | **At least one single array element** satisfies **all** criteria simultaneously |

Why does `$elemMatch` matter? Consider a `grades` document:

```json
{
  "student_id": 1,
  "scores": [
    { "type": "exam", "score": 65.0 },
    { "type": "quiz", "score": 92.0 }
  ]
}
```

- Querying `{"scores.type": "exam", "scores.score": {$gt: 80}}` **incorrectly matches** this student because the *first* element has `type: "exam"` and the *second* element has `score: 92.0 > 80`!
- Querying with **`$elemMatch`** guarantees both conditions hold on the **same array element**:

```javascript
db.grades.find({
  "scores": {
    $elemMatch: { "type": "exam", "score": { $gt: 80 } }
  }
})
```

### 5.13 Deleting Documents (`deleteOne` and `deleteMany`)

```javascript
db.student.deleteOne({ "name": "Anh" })             // Deletes the first match
db.student.deleteOne({ "likes.best": "sport" })     // Deletes first match by nested field
db.student.deleteMany({ "name": "Anh" })            // Deletes ALL matching documents
// Returns: { acknowledged: true, deletedCount: 4 }
```

### 5.14 Updating Documents (`updateOne` and `updateMany`)

Update methods take a **filter** document and an **update** specification using atomic update operators:

```javascript
// Update first matching document
db.student.updateOne({ "name": "Thai" }, { $set: { "name": "Anh" } })

// Update all matching documents
db.student.updateMany({ "name": "Thai" }, { $set: { "address": "Ha Noi" } })

// Update every document in the collection (empty filter {})
db.student.updateMany({}, { $set: { "address": "Ha Noi" } })
```

### 5.15 Atomic Update Operators

| Operator | Behavior | Example |
| :--- | :--- | :--- |
| **`$set`** | Sets or overwrites a field's value (creates the field if absent) | `db.student.updateMany({"name": "Hoa"}, {$set: {"address": "Ho Chi Minh"}})` |
| **`$unset`** | Removes a field from matching documents | `db.student.updateMany({}, {$unset: {"address": ""}})` |
| **`$rename`** | Renames a field key | `db.student.updateMany({}, {$rename: {"hobbies_list": "hobbies"}})` |
| **`$inc`** | Increments (or decrements if negative) a numeric field | `db.student.updateMany({"age": 20}, {$inc: {"age": 1}})` |
| **`$push`** | Appends a value to an array field | `db.student.updateMany({"name": "Hoa"}, {$push: {"hobbies": "reading"}})` |

Multiple update operators can be combined atomically in a single call:

```javascript
db.student.updateMany(
  {},
  { $unset: { "address": "" }, $rename: { "hobbies_list": "hobbies" } }
)
```

---

## 6. SQL vs. MQL Translation & AI/ML Data Engineering Context

| Operation | SQL | MongoDB Query Language (MQL) |
| :--- | :--- | :--- |
| Filter rows | `SELECT * FROM trips WHERE tripduration > 400;` | `db.trips.find({"tripduration": {$gt: 400}})` |
| Projection + Sort + Limit | `SELECT name, number_of_employees FROM companies ORDER BY number_of_employees DESC LIMIT 10;` | `db.companies.find({}, {"name": 1, "number_of_employees": 1, "_id": 0}).sort({"number_of_employees": -1}).limit(10)` |
| Count rows | `SELECT COUNT(*) FROM companies WHERE number_of_employees > 100000;` | `db.companies.countDocuments({"number_of_employees": {$gt: 100000}})` |
| Row-wise column comparison | `SELECT * FROM routes WHERE src_airport = dst_airport;` | `db.routes.find({$expr: {$eq: ["$src_airport", "$dst_airport"]}})` |
| Null check | `SELECT * FROM trips WHERE start_station IS NULL;` | `db.trips.find({"start station name": {$type: 10}})` |
| Update records | `UPDATE student SET age = age + 1 WHERE age = 20;` | `db.student.updateMany({"age": 20}, {$inc: {"age": 1}})` |
| Delete records | `DELETE FROM student WHERE name = 'Anh';` | `db.student.deleteMany({"name": "Anh"})` |

In ML and AI pipelines, document stores are widely used for storing **raw crawled JSON**, **LLM prompt/completion audit logs**, **multi-modal annotation metadata** (variable numbers of bounding boxes per image), and **chunked text + metadata for RAG pipelines**.

---

## 7. Notebooks and Datasets in This Session

- **Datasets ([`data/README.md`](data/README.md)):** Self-contained JSON collections (`students.json`, `grades.json`, `companies.json`, `trips.json`, `inspections.json`, `routes.json`) modeling the lecture examples.
- **Notebook 01 ([`01_nosql_concepts_and_crud_basics.ipynb`](notebooks/01_nosql_concepts_and_crud_basics.ipynb)):** Pure-Python MQL document engine, JSON/BSON types, `_id` validation, `insertOne`/`insertMany`, `findOne`/`find`, `deleteOne`/`deleteMany`, and `updateOne`/`updateMany`.
- **Notebook 02 ([`02_mql_operators_projections_and_cursors.ipynb`](notebooks/02_mql_operators_projections_and_cursors.ipynb)):** Comparison, logical (including duplicate-key and `$ne` vs `$not` traps), `$expr`, `$exists`, `$type`, cursor chaining (`sort`, `skip`, `limit`, `count`), and projections across `companies`, `trips`, and `routes`.
- **Notebook 03 ([`03_nested_arrays_updates_and_practice_lab.ipynb`](notebooks/03_nested_arrays_updates_and_practice_lab.ipynb)):** Dot-notation subdocument queries, array operators (`$all`, `$size`, `$elemMatch`), atomic update operators (`$set`, `$unset`, `$rename`, `$inc`, `$push`), and worked practice exercises with assertions.

---

## References

- MongoDB Manual — CRUD Operations & Query Operators: <https://www.mongodb.com/docs/manual/crud/>
- MongoDB Manual — BSON Types Reference: <https://www.mongodb.com/docs/manual/reference/bson-types/>
- MongoDB Manual — Update Operators Reference: <https://www.mongodb.com/docs/manual/reference/operator/update/>
- DB-Engines Rankings (Key-Value, Graph, Document Stores): <https://db-engines.com/en/ranking/document+store>
- Kleppmann, M. *Designing Data-Intensive Applications* (Chapter 2: Data Models and Query Languages). O'Reilly Media.
