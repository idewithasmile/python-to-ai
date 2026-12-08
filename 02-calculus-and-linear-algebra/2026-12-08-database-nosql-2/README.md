# Database — NoSQL (2): Aggregation Framework, Indexes, and PyMongo

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-08 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, aggregation stage & expression operator catalog, B-tree indexing & `explain()` diagnostics, PyMongo driver reference, and three executable Python notebooks.

---

## Overview

In [Database — NoSQL (1)](../2026-12-02-database-nosql-1/), we introduced document modeling and single-document or basic cursor operations using the MongoDB Query Language (MQL) (`find`, `sort`, `limit`, `updateOne`, `deleteMany`). While `find()` is ideal for retrieving and projecting stored documents, analytical and machine learning data pipelines routinely require **multi-step server-side transformations**: filtering subsets, computing derived numerical or temporal features, reshaping nested arrays, grouping records into summary statistics or histogram buckets, and running parallel facets over the same data stream.

This session develops the three pillars needed to move from basic CRUD queries to **production-grade NoSQL analytics and Python application integration**:

1. **The MongoDB Aggregation Framework:** Composing sequential pipeline stages (`$match`, `$project`, `$addFields`, `$sort`, `$skip`, `$limit`, `$count`, `$group`, `$bucket`, `$bucketAuto`, `$facet`, `$sortByCount`) powered by rich **expression operators** (arithmetic, string, date, comparison, array, conditional) alongside user and system variables (`$$NOW`, `$$CLUSTER_TIME`, `$$ROOT`).
2. **Indexes and Query Performance:** Understanding why unindexed queries trigger full collection scans (`COLLSCAN`, $O(N)$), how MongoDB uses **B-tree indexes** (`IXSCAN`, $O(\log N)$) to accelerate lookups, how to diagnose plans with `.explain("executionStats")`, and how to design **single-field**, **compound** (left-to-right prefix rule), and **partial** indexes.
3. **MongoDB Drivers and PyMongo:** Connecting Python applications to MongoDB instances or Atlas clusters using `pymongo` (`MongoClient`), translating `mongosh` camelCase commands into Pythonic snake_case methods (`find_one`, `insert_many`, `aggregate`), and executing multi-stage pipelines cleanly from Python.

---

## Learning outcomes

By the end of this session, you should be able to:

- Design multi-stage **aggregation pipelines** (`db.collection.aggregate([...])`) that filter early with `$match`, reshape fields with `$project` and `$addFields`, and compute group summaries with `$group`.
- Apply **arithmetic, string, date, comparison, array, and conditional expression operators** (`$divide`, `$round`, `$concat`, `$month`, `$arrayElemAt`, `$cond`, `$ifNull`, `$switch`) inside pipeline stages, and explain when `$expr` is required inside `$match`.
- Segment numerical distributions into manual or equi-depth histograms with `$bucket` and `$bucketAuto`, combine multiple analytical views in one pass with `$facet`, and rank category frequencies with `$sortByCount`.
- Interpret `.explain("executionStats")` output (`stage`, `nReturned`, `executionTimeMillis`, `totalKeysExamined`, `totalDocsExamined`) to distinguish `COLLSCAN` from `IXSCAN`.
- Design **compound indexes** following the prefix rule (and ESR ordering) and **partial indexes** (`partialFilterExpression`) to reduce index memory footprint without sacrificing selectivity.
- Connect Python code to MongoDB with **`pymongo.MongoClient`** and run end-to-end CRUD and aggregation pipelines safely without hardcoded credentials.

---

## 1. The Aggregation Framework

### 1.1 Pipeline Architecture

Standard MQL `find()` queries evaluate a single filter and optional projection. The **Aggregation Framework** processes a collection through an ordered **pipeline** of stages:

```javascript
db.collection_name.aggregate(
  [ { stage_1 }, { stage_2 }, ..., { stage_N } ],
  { options }
)
```

Each stage receives a stream of documents from the preceding stage, transforms or aggregates them, and passes the resulting stream forward:

```mermaid
flowchart LR
    IN["Input Collection"] --> S1["Stage 1: $match (Filter)"]
    S1 --> S2["Stage 2: $project (Reshape)"]
    S2 --> S3["Stage 3: $group (Aggregate)"]
    S3 --> OUT["Result Stream"]
```

Consider the motivating analytical question: *"Take all companies founded between 2005 and 2010 and group them by `category_code`. How many companies are there per category?"* This decomposes naturally into three stages:

1. **`$match`**: retain only companies with `2005 <= founded_year <= 2010`.
2. **`$project`**: pass forward only `category_code` (reducing per-document memory).
3. **`$group`** (or `$sortByCount`): group by `"$category_code"` and count documents per category.

> [!TIP]
> Always place **`$match`** (and **`$sort`** when backed by an index) **as early as possible** in the pipeline. Early `$match` stages can exploit collection indexes (`IXSCAN`) and shrink the number of documents flowing through expensive downstream stages.

---

### 1.2 Filtering Stage: `$match`

`$match` filters documents using standard MQL query predicates. Unlike `find(query, projection)`, `$match` **does not accept a projection parameter**—field selection belongs in `$project` or `$unset`.

```javascript
// Range filter on companies founded between 2005 and 2010 (inclusive)
db.companies.aggregate([
  { $match: { "founded_year": { $gte: 2005, $lte: 2010 } } }
])

// Equivalent discrete membership filter using $in
db.companies.aggregate([
  { $match: { "founded_year": { $in: [2005, 2006, 2007, 2008, 2009, 2010] } } }
])
```

Date filtering example on `trips`:

```javascript
// Return all trips whose stop time is after 2016-01-05
db.trips.aggregate([
  { $match: { "stop time": { $gt: ISODate("2016-01-05") } } }
])
```

---

### 1.3 Reshaping Stage: `$project`

`$project` passes documents to the next stage with a specified set of fields—including existing fields (`1`), suppressed fields (`0`), renamed aliases, or newly computed expressions.

- Prefixing a field name with **`$`** inside a string (for example, `"$number_of_employees"`) **dereferences the field value** from the current document.

```javascript
// 1. Filter companies (2005-2010) and keep only founded_year and category_code
db.companies.aggregate([
  { $match: { "founded_year": { $gte: 2005, $lte: 2010 } } },
  { $project: { "founded_year": 1, "category_code": 1 } }
])

// 2. Keep original field AND create a renamed alias
db.companies.aggregate([
  {
    $project: {
      "number_of_employees": 1,
      "no_of_employees": "$number_of_employees"
    }
  }
])

// 3. Extract nested array coordinates via dot notation
db.trips.aggregate([
  {
    $project: {
      "start station location": "$start station location.coordinates"
    }
  }
])

// 4. Filter Houston zips with population > 40,000 and suppress _id
db.zips.aggregate([
  { $match: { "city": "HOUSTON", "pop": { $gt: 40000 } } },
  { $project: { "pop": 1, "zip": 1, "_id": 0 } }
])
```

---

### 1.4 Arithmetic Expression Operators

Expression operators evaluate inside `$project`, `$addFields`, `$group`, or `$match` (when wrapped in `$expr`).

| Operator | Syntax | Description |
| :--- | :--- | :--- |
| **`$add`** | `{$add: [exp1, exp2, ...]}` | Sum of numeric expressions (also adds milliseconds to dates) |
| **`$subtract`** | `{$subtract: [exp1, exp2]}` | Difference `exp1 - exp2` |
| **`$multiply`** | `{$multiply: [exp1, exp2, ...]}` | Product of numeric expressions |
| **`$divide`** | `{$divide: [exp1, exp2]}` | Floating-point quotient `exp1 / exp2` |
| **`$round`** | `{$round: [exp, decimals]}` | Rounds `exp` to `decimals` decimal places |
| **`$abs` / `$ceil` / `$floor` / `$trunc`** | `{$op: exp}` | Absolute value, ceiling, floor, and integer truncation |
| **`$pow` / `$sqrt` / `$exp` / `$ln` / `$log` / `$mod`** | `{$pow: [base, exp]}`, etc. | Exponentiation, square root, logarithms, and remainder |

```javascript
// Convert tripduration (seconds) into minutes/hours and round to 1 decimal place
db.trips.aggregate([
  {
    $project: {
      "tripduration": 1,
      "tripduration_mins": { $round: [{ $divide: ["$tripduration", 60] }, 1] }
    }
  }
])
```

#### The `$expr` Requirement in `$match`

Compare these two `$match` queries:

- **Query A (Invalid MQL query syntax):**
  `{"birth year": {$gt: {$multiply: ["$tripduration", 3]}}}`  
  Standard `$match` field predicates treat `{$multiply: ...}` as a literal nested subdocument to compare against, not an arithmetic expression to evaluate!
- **Query B (Valid with `$expr`):**

```javascript
db.trips.aggregate([
  {
    $match: {
      $expr: {
        $gt: [{ $multiply: ["$tripduration", 3] }, "$birth year"]
      }
    }
  }
])
```

`$expr` switches the `$match` evaluator into **aggregation-expression mode**, enabling arithmetic computation and cross-field comparisons (`$fieldA` vs `$fieldB`) inside `$match`.

---

### 1.5 String Expression Operators

| Operator | Syntax | Description |
| :--- | :--- | :--- |
| **`$concat`** | `{$concat: [exp1, exp2, ...]}` | Concatenates strings (returns `null` if any argument is `null`) |
| **`$toLower` / `$toUpper`** | `{$toUpper: exp}` | Converts string case |
| **`$split`** | `{$split: [string, delimiter]}` | Splits a string into an array of substrings |
| **`$substrBytes`** | `{$substrBytes: [string, index, count]}` | Extracts a UTF-8 byte substring |
| **`$indexOfBytes`** | `{$indexOfBytes: [string, substring]}` | Returns zero-based byte index or `-1` |
| **`$ltrim` / `$rtrim` / `$trim`** | `{$ltrim: {input: exp}}` | Strips leading/trailing whitespace or characters |
| **`$regexMatch` / `$regexFind`** | `{$regexMatch: {input: exp, regex: pat, options: "i"}}` | Tests or extracts regular expression matches |
| **`$toString` / `$dateToString` / `$dateFromString`** | `{$toString: exp}` | Type conversion between strings, numbers, and dates |

```javascript
// Build a readable route string per trip
db.trips.aggregate([
  {
    $project: {
      "start station name": 1,
      "journey": {
        $concat: ["$start station name", " - ", "$end station name"]
      }
    }
  }
])
```

---

### 1.6 Date Expression Operators

| Operator | Syntax | Description |
| :--- | :--- | :--- |
| **`$month` / `$dayOfMonth` / `$dayOfWeek` / `$hour` / `$second`** | `{$month: dateExp}` | Extracts calendar or clock components |
| **`$isoWeek`** | `{$isoWeek: dateExp}` | ISO-8601 week number (`1`–`53`) |
| **`$dateAdd`** | `{$dateAdd: {startDate: exp, unit: "day", amount: 7}}` | Shifts a date forward/backward by a calendar unit |
| **`$dateDiff`** | `{$dateDiff: {startDate: d1, endDate: d2, unit: "minute"}}` | Computes integer elapsed units between two dates |
| **`$dateTrunc`** | `{$dateTrunc: {date: exp, unit: "month"}}` | Truncates a timestamp to the start of a bucket |
| **`$dateFromParts` / `$dateFromString` / `$dateToString`** | `{$dateToString: {date: exp, format: "%Y-%m-%d"}}` | Constructs or formats date objects |

```javascript
db.trips.aggregate([
  {
    $project: {
      "start time": 1,
      "month_no": { $month: "$start time" }
    }
  }
])
```

---

### 1.7 Comparison Expression Operators

Aggregation comparison expressions take a **two-element array** `[exp1, exp2]` and return a **boolean** (or `-1 / 0 / 1` for `$cmp`):

| Operator | Syntax | Return Type |
| :--- | :--- | :--- |
| `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte` | `{$gt: [exp1, exp2]}` | Boolean (`true` / `false`) |
| `$cmp` | `{$cmp: [exp1, exp2]}` | `-1` (`exp1 < exp2`), `0` (`exp1 == exp2`), `1` (`exp1 > exp2`) |

Notice how the same operator behaves differently depending on context:

```javascript
// 1. Standard $match predicate: {field: {$gt: value}}
db.trips.aggregate([{ $match: { "tripduration": { $gt: 100 } } }])

// 2. Expression mode inside $match via $expr
db.trips.aggregate([{ $match: { $expr: { $gt: ["$tripduration", 100] } } }])

// 3. Expression mode inside $project to emit a boolean feature flag
db.trips.aggregate([
  {
    $project: {
      "tripduration": 1,
      "over100flag": { $gt: ["$tripduration", 100] }
    }
  }
])
```

---

### 1.8 Array Expression Operators

| Operator | Syntax | Description |
| :--- | :--- | :--- |
| **`$isArray`** | `{$isArray: exp}` | Returns `true` if `exp` evaluates to an array |
| **`$size`** | `{$size: arrayExp}` | Number of elements in the array |
| **`$arrayElemAt`** | `{$arrayElemAt: [arrayExp, idx]}` | Element at index `idx` (supports negative indices) |
| **`$first` / `$last`** | `{$first: arrayExp}` | First or last element of an array |
| **`$concatArrays`** | `{$concatArrays: [arr1, arr2, ...]}` | Concatenates multiple arrays into one |
| **`$slice`** | `{$slice: [arrayExp, n]}` | Returns a sub-slice of length `n` |
| **`$in`** | `{$in: [valueExp, arrayExp]}` | Boolean check whether `valueExp` appears in `arrayExp` |
| **`$indexOfArray`** | `{$indexOfArray: [arrayExp, valueExp]}` | First matching index or `-1` |
| **`$reverseArray`** | `{$reverseArray: arrayExp}` | Reverses element order |
| **`$range` / `$zip`** | `{$range: [start, end, step]}` | Generates integer sequences or zips parallel arrays |
| **`$reduce`** | `{$reduce: {input: arr, initialValue: v0, in: expr}}` | Folds an array into a single aggregated value |
| **`$objectToArray`** | `{$objectToArray: docExp}` | Converts `{k: v}` documents into `[{k, v}, ...]` arrays |

```javascript
// Check whether scores is an array and extract the first assessment object
db.grades.aggregate([
  {
    $project: {
      "scores": 1,
      "is_array": { $isArray: "$scores" },
      "first_element": { $first: "$scores" }
    }
  }
])
```

---

### 1.9 Conditional Expression Operators

| Operator | Syntax | Behavior |
| :--- | :--- | :--- |
| **`$cond`** | `{$cond: {if: boolExp, then: tExp, else: fExp}}` | Binary if-then-else branching |
| **`$ifNull`** | `{$ifNull: [exp1, ..., fallback]}` | Returns the first non-null, non-missing expression |
| **`$switch`** | `{$switch: {branches: [{case: c1, then: t1}, ...], default: d}}` | Multi-branch conditional dispatch |

```javascript
// 1. Impute missing or null employee counts with 0
db.companies.aggregate([
  {
    $project: {
      "name": 1,
      "number_of_employees": { $ifNull: ["$number_of_employees", 0] }
    }
  }
])

// 2. Bucket companies into "large" vs "not large" labels
db.companies.aggregate([
  {
    $project: {
      "number_of_employees": 1,
      "size_employees": {
        $cond: {
          if: { $gt: ["$number_of_employees", 1000] },
          then: "large",
          else: "not large"
        }
      }
    }
  }
])
```

---

### 1.10 Adding Fields Without Dropping Existing Ones: `$addFields`

While `$project` drops any field not explicitly listed as `1`, **`$addFields`** preserves every existing field on the document and appends (or overwrites) specified computed fields. Like `$project`, `$addFields` accepts expression operators directly without `$expr`:

```javascript
db.trips.aggregate([
  {
    $addFields: {
      "tripduration_mins": { $divide: ["$tripduration", 60] }
    }
  }
])
```

---

### 1.11 Cursor Stages: `$sort`, `$limit`, `$skip`, and `$count`

| Stage | Syntax | Behavior |
| :--- | :--- | :--- |
| **`$sort`** | `{$sort: {field1: 1, field2: -1}}` | Orders documents (`1` ascending, `-1` descending) |
| **`$limit`** | `{$limit: n}` | Keeps at most the first `n` documents |
| **`$skip`** | `{$skip: n}` | Discards the first `n` documents |
| **`$count`** | `{$count: "output_field_name"}` | Emits a single document `{"output_field_name": total}` |

```javascript
// Longest trip excluding the single top outlier
db.trips.aggregate([
  { $sort: { "tripduration": -1 } },
  { $limit: 2 },
  { $skip: 1 }
])

// Count trips exceeding 100 seconds
db.trips.aggregate([
  { $match: { "tripduration": { $gt: 100 } } },
  { $count: "total" }
])
```

> [!WARNING]
> Stage order matters: `[$sort, $limit: 2, $skip: 1]` yields at most $2 - 1 = 1$ document (the 2nd longest trip), whereas `[$sort, $skip: 1, $limit: 2]` skips the 1st and returns the 2nd and 3rd longest trips.

---

### 1.12 Grouping Stage: `$group`

`$group` partitions incoming documents by an **`_id` key expression** and computes one or more **accumulator expressions** per distinct group:

```javascript
{
  $group: {
    "_id": <grouping_expression>,   // null groups the entire collection into 1 summary doc
    "field1": { <accumulator1>: <expression1> },
    "field2": { <accumulator2>: <expression2> }
  }
}
```

Common accumulators include `$sum` (`{$sum: 1}` for counts, `{$sum: "$field"}` for totals), `$avg`, `$min`, `$max`, `$first`, `$last`, `$push` (collect all values into an array), and `$addToSet` (collect unique values).

```javascript
// 1. Distinct category codes (no accumulators)
db.companies.aggregate([
  { $group: { "_id": "$category_code" } }
])

// 2. Average employees per category, sorted ascending
db.companies.aggregate([
  {
    $group: {
      "_id": "$category_code",
      "avg_employees": { $avg: "$number_of_employees" }
    }
  },
  { $sort: { "avg_employees": 1 } }
])
```

---

### 1.13 Bucketing Histograms: `$bucket` and `$bucketAuto`

#### `$bucket` (Explicit Boundaries)

`$bucket` assigns each document into a half-open interval $[\text{lower}_i, \text{lower}_{i+1})$ defined by `boundaries`, sending out-of-range values to `default`:

```javascript
db.trips.aggregate([
  {
    $bucket: {
      groupBy: "$tripduration",
      boundaries: [0, 100, 1000, 10000],
      default: "other",
      output: {
        "avg_duration": { $avg: "$tripduration" },
        "count": { $sum: 1 }
      }
    }
  }
])
```

#### `$bucketAuto` (Automatic Equi-Depth Buckets)

When the data range is unknown or heavily skewed, `$bucketAuto` automatically determines boundaries so documents are distributed as evenly as possible across `buckets` bins:

```javascript
db.trips.aggregate([
  {
    $bucketAuto: {
      groupBy: "$tripduration",
      buckets: 5,
      output: {
        "avg_duration": { $avg: "$tripduration" },
        "count": { $sum: 1 }
      }
    }
  }
])
```

---

### 1.14 Multi-Pipeline Fan-Out: `$facet`

`$facet` executes **multiple independent sub-pipelines** over the same incoming stream inside a single stage, returning one document whose fields hold each sub-pipeline's output array:

```javascript
db.trips.aggregate([
  {
    $facet: {
      "BucketManual": [
        {
          $bucket: {
            groupBy: "$tripduration",
            boundaries: [0, 100, 1000],
            default: "other"
          }
        }
      ],
      "BucketAuto": [
        {
          $bucketAuto: {
            groupBy: "$tripduration",
            buckets: 5
          }
        }
      ]
    }
  }
])
```

This is widely used in search UIs and analytics dashboards to compute pagination results, category counts, and price/duration histograms in a **single database round-trip**.

---

### 1.15 Frequency Ranking Shorthand: `$sortByCount`

`$sortByCount: <expr>` is a concise shorthand for grouping by `<expr>`, counting documents, and sorting descending by count:

```javascript
// Equivalent pipelines:
db.trips.aggregate([{ $sortByCount: "$usertype" }])

db.trips.aggregate([
  { $group: { "_id": "$usertype", "count": { $sum: 1 } } },
  { $sort: { "count": -1 } }
])
```

---

### 1.16 User Variables and System Variables

#### Modular Pipelines with Variables

Because stages are ordinary objects/dictionaries, complex pipelines can be composed from named stage variables:

```javascript
const stage1 = { $match: { "founded_year": { $gte: 2005, $lte: 2010 } } };
const stage2 = { $project: { "category_code": 1 } };
const stage3 = { $sortByCount: "$category_code" };

db.companies.aggregate([stage1, stage2, stage3]);
```

#### Built-in System Variables (`$$`)

System variables are prefixed with double dollar signs (`$$`):

| Variable | Meaning |
| :--- | :--- |
| **`$$NOW`** | Current datetime of the aggregation operation |
| **`$$CLUSTER_TIME`** | Current logical cluster timestamp (replica sets / sharded clusters) |
| **`$$ROOT`** | The entire top-level document currently being processed by the stage |

```javascript
db.grades.aggregate([
  {
    $project: {
      "student_id": 1,
      "scores": 1,
      "datetime": "$$NOW",
      "timestamp": "$$CLUSTER_TIME"
    }
  }
])
```

---

## 2. Indexes and Query Performance

### 2.1 `COLLSCAN` vs. B-Tree `IXSCAN`

Without an index on the queried field, MongoDB performs a **Collection Scan (`COLLSCAN`)**: it reads every document in the collection from disk/memory in $O(N)$ time.

```mermaid
flowchart TD
    Q["Query: find({ name: 'Thai' })"] --> NO["No Index -> COLLSCAN: Inspect all N documents O(N)"]
    Q --> YES["With Index -> IXSCAN: Traverse B-Tree O(log N) -> FETCH matched docs"]
```

MongoDB stores indexes using a **B-tree** (balanced search tree) data structure that maps ordered field keys directly to document record pointers:

```text
                [ name: "Chi" ]
               /               \
     [ name: "Anh" ]       [ name: "Thai" ]
                           /              \
                 [ name: "Hoa" ]      [ name: "Thao" ]
```

#### Creating and Dropping Indexes

```javascript
// Create a single-field ascending (1) or compound ascending/descending (-1) index
db.collection.createIndex({ "first_name": 1, "last_name": -1 })

// Drop an index by name or key specification
db.collection.dropIndex("last_name_1")
```

#### Benchmarking with `.explain("executionStats")`

Compare an unindexed query vs. an indexed query on the full 9,500-document `companies` collection:

```javascript
db.companies.aggregate([
  { $match: { "number_of_employees": { $gt: 1000 } } }
]).explain("executionStats")
```

| Metric in `executionStats` | Without Index (`COLLSCAN`) | With Index `{"number_of_employees": 1}` (`IXSCAN`) |
| :--- | :---: | :---: |
| **`winningPlan.stage`** | `COLLSCAN` | `FETCH` (inputStage: `IXSCAN`) |
| **`nReturned`** | `114` | `114` |
| **`totalKeysExamined`** | `0` | `114` |
| **`totalDocsExamined`** | `9500` (100% of collection) | `114` (only matching docs) |
| **`executionTimeMillis`** | `87 ms` | `7 ms` (~12x faster) |

---

### 2.2 Compound Indexes and the Prefix Rule

A **compound index** indexes multiple fields together in a single B-tree ordered lexicographically by the first key, then the second key, and so on:

```javascript
db.grades.createIndex({ "student_id": 1, "class_id": 1 })
```

On the 100,000-document `grades` collection, observe which queries can use `student_id_1_class_id_1`:

| Query | Uses Index? | `winningPlan` | `totalKeysExamined` | `totalDocsExamined` | `executionTimeMillis` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `{"student_id": 1, "class_id": 329}` (no index) | No | `COLLSCAN` | `0` | `100000` | `58 ms` |
| `{"student_id": 1, "class_id": 329}` (with index) | **Yes** | `FETCH` + `IXSCAN` | `1` | `1` | `1 ms` |
| `{"student_id": 1}` (leading prefix) | **Yes** | `FETCH` + `IXSCAN` | `10` | `10` | `0 ms` |
| `{"class_id": 329}` (non-prefix trailing key) | **No** | `COLLSCAN` | `0` | `100000` | `57 ms` |

**Why does `{"class_id": 329}` fail to use the index?**  
In a compound index `(student_id, class_id)`, entries are sorted primarily by `student_id`, and only sorted by `class_id` *within* each fixed `student_id` (analogous to looking up a phone book sorted by `(LastName, FirstName)` when you only know `FirstName`). Consequently, a compound index `(A, B, C)` accelerates queries on **leading prefixes**: `(A)`, `(A, B)`, and `(A, B, C)`.

> [!TIP]
> **The ESR Rule for Compound Indexes:** Order compound index keys as **Equality** fields first, **Sort** fields second, and **Range** fields last to minimize scanned index keys and avoid in-memory sorts.

---

### 2.3 Partial Indexes

A **partial index** indexes only the subset of documents that satisfy a `partialFilterExpression`, shrinking index RAM/disk footprint and write overhead:

```javascript
db.trips.createIndex(
  { "tripduration": 1 },
  { partialFilterExpression: { "tripduration": { $gt: 100 } } }
)
```

The query planner uses a partial index **only when it can prove that every document matching the query is guaranteed to satisfy `partialFilterExpression`**:

- `db.trips.find({"tripduration": {$gt: 150}})` $\rightarrow$ **Uses `IXSCAN`**, because $d > 150 \implies d > 100$ (every result is in the partial index).
- `db.trips.find({"tripduration": {$lt: 100}})` $\rightarrow$ **Falls back to `COLLSCAN`**, because documents with $d < 100$ are excluded from the index.

---

## 3. MongoDB Drivers and PyMongo

### 3.1 Architecture and Installation

Application backends rarely execute shell scripts directly; instead, they communicate with MongoDB (self-hosted or Atlas) via an official **driver** over the MongoDB wire protocol:

```mermaid
flowchart LR
    APP["Python Application (PyMongo Driver)"] -->|"MongoDB Wire Protocol"| ATLAS["MongoDB Server / Atlas Cluster"]
```

Install the official Python driver:

```bash
pip install pymongo
```

### 3.2 Connecting Safely with `MongoClient`

Never commit live database usernames or passwords in notebooks or source files. Read the connection URI from an environment variable:

```python
import os
from pymongo import MongoClient

uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
client = MongoClient(uri)
```

### 3.3 `mongosh` vs. PyMongo API Mapping

PyMongo follows PEP 8 **snake_case** method names and requires string keys in Python dictionaries (all MQL `$` operators must be quoted strings in Python):

| Operation | `mongosh` (JavaScript) | PyMongo (Python) |
| :--- | :--- | :--- |
| List databases | `show dbs` | `client.list_database_names()` |
| Select database & collection | `use sample; db.grades` | `sample = client.sample; grades = sample.grades` |
| List collections | `show collections` | `sample.list_collection_names()` |
| Insert many | `db.student.insertMany([...])` | `test_db.student.insert_many([...])` |
| Find one / many | `db.grades.findOne()` / `find()` | `sample.grades.find_one()` / `sample.grades.find()` |
| Aggregate | `db.student.aggregate([...])` | `test_db.student.aggregate([{"$match": {"name": "Thai"}}])` |
| Create / drop index | `db.col.createIndex({a: 1})` | `col.create_index([("a", 1)])` / `col.drop_index("a_1")` |

### 3.4 Complete PyMongo CRUD + Aggregation Workflow

```python
import pprint

test_db = client.test_db_shell

# Insert polymorphic student and grade records
test_db.student.insert_many(
    [
        {"name": "Thai", "age": 20},
        {"name": "Thai", "age": 25},
        {"student_id": 1, "class_id": 1, "score": 10},
    ]
)

# Inspect all records
for doc in test_db.student.find():
    pprint.pprint(doc)

# Execute an Aggregation Pipeline from Python
pipeline_agg = [
    {"$match": {"name": "Thai"}},
    {"$project": {"age": 1}},
]
for doc in test_db.student.aggregate(pipeline_agg):
    pprint.pprint(doc)
```

---

## 4. SQL vs. MongoDB Aggregation & AI/ML Data Engineering

| SQL Construct | MongoDB Aggregation Stage / Operator |
| :--- | :--- |
| `WHERE condition` | `{$match: {condition}}` |
| `SELECT col1, col2 AS alias` | `{$project: {col1: 1, alias: "$col2", _id: 0}}` |
| `SELECT *, expr AS new_col` | `{$addFields: {new_col: <expr>}}` |
| `CASE WHEN ... THEN ... ELSE ... END` | `$cond` / `$switch` |
| `COALESCE(col, 0)` | `{$ifNull: ["$col", 0]}` |
| `GROUP BY k` with `COUNT(*)`, `AVG(x)` | `{$group: {_id: "$k", count: {$sum: 1}, avg_x: {$avg: "$x"}}}` |
| `GROUP BY k` ordered by `COUNT(*) DESC` | `{$sortByCount: "$k"}` |
| `ORDER BY x DESC OFFSET m LIMIT n` | `{$sort: {x: -1}}, {$skip: m}, {$limit: n}` |
| Histogram / `WIDTH_BUCKET` / `NTILE` | `$bucket` / `$bucketAuto` |

In ML and AI systems, the Aggregation Framework is commonly used to compute **training-set class distributions** (`$sortByCount`), derive **feature columns** (`$addFields` with arithmetic/date expressions) prior to loading into Pandas or PyTorch, and build **multi-facet retrieval diagnostics** (`$facet`) while keeping latency predictable via **compound and partial indexes**.

---

## 5. Notebooks and Datasets in This Session

All three notebooks run completely offline against a zero-dependency local Python MongoDB Aggregation, B-Tree Index, and PyMongo-compatible engine (with optional live `MONGODB_URI` support in Notebook 03):

- **Datasets ([`data/README.md`](data/README.md)):** Representative JSON collections (`companies.json`, `trips.json`, `zips.json`, `grades.json`, `posts.json`).
- **Notebook 01 ([`01_aggregation_pipeline_and_expressions.ipynb`](notebooks/01_aggregation_pipeline_and_expressions.ipynb)):** Multi-stage pipelines (`$match`, `$project`, `$addFields`, `$sort`, `$limit`, `$skip`, `$count`), arithmetic/string/date/comparison/array/conditional operators, `$expr`, and system variables (`$$NOW`, `$$CLUSTER_TIME`, `$$ROOT`).
- **Notebook 02 ([`02_grouping_bucketing_facets_and_indexes.ipynb`](notebooks/02_grouping_bucketing_facets_and_indexes.ipynb)):** `$group`, `$bucket`, `$bucketAuto`, `$facet`, `$sortByCount`, modular pipeline stages, and B-tree index benchmarks (`COLLSCAN` vs `IXSCAN`, compound index prefix rule, partial index selectivity) with Matplotlib plots.
- **Notebook 03 ([`03_pymongo_crud_aggregation_and_practice_lab.ipynb`](notebooks/03_pymongo_crud_aggregation_and_practice_lab.ipynb)):** PyMongo-compatible client workflow (`list_database_names`, `list_collection_names`, `insert_many`, `find_one`, `find`, `aggregate`, `create_index`) and a self-checking Practice Lab covering the full session.

---

## References

- MongoDB Manual — Aggregation Pipeline Stages: <https://www.mongodb.com/docs/manual/reference/operator/aggregation-pipeline/>
- MongoDB Manual — Aggregation Expression Operators: <https://www.mongodb.com/docs/manual/reference/operator/aggregation/>
- MongoDB Manual — Indexes (Single Field, Compound, Partial): <https://www.mongodb.com/docs/manual/indexes/>
- MongoDB Manual — Explain Results (`executionStats`): <https://www.mongodb.com/docs/manual/reference/explain-results/>
- PyMongo Official Documentation: <https://pymongo.readthedocs.io/>
