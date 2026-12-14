# SQL for Big Data

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-14 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering Big Data fundamentals, the Apache Hadoop ecosystem (HDFS, YARN, MapReduce), Apache Spark architecture, and PySpark SQL / DataFrame analytics, paired with two clean, portable PySpark notebooks.

---

## Overview

Modern machine learning and analytics pipelines routinely operate on datasets ranging from gigabytes to petabytes—far beyond the memory and disk throughput of a single workstation. Traditional relational databases and single-node tools like in-memory Python scripts struggle when data volume, ingestion speed, and schema diversity scale simultaneously.

This session introduces distributed storage and SQL-style analytical processing through two foundational open-source ecosystems:

1. **Apache Hadoop:** Distributed storage via **HDFS** (Hadoop Distributed File System), cluster resource scheduling via **YARN**, and batch parallel computation via **MapReduce**.
2. **Apache Spark & PySpark SQL:** An in-memory, unified analytics engine that supersedes MapReduce for iterative workloads, exposing high-level **DataFrames** and ANSI-style **Spark SQL** queries through Python.

By the end of the session, you will understand how distributed file blocks, shuffle-and-sort pipelines, and Spark's `SparkSession` abstraction work together to execute relational operations (`SELECT`, `FILTER`, `GROUP BY`, `JOIN`) across a cluster.

---

## Learning outcomes

By the end of this session, you should be able to:

- Define **Big Data** using the **3 Vs** (Volume, Velocity, Variety), distinguish structured, semi-structured, and unstructured data, and convert between binary storage units from bits to yottabytes.
- Explain the three core layers of **Apache Hadoop**—**HDFS** (NameNode, DataNode, 128 MB blocks), **YARN** (resource negotiation and scheduling), and **MapReduce** (`InputReader` → `Map` → `Partition` → `Shuffle & Sort` → `Reduce`).
- Compare **Hadoop MapReduce** and **Apache Spark** across execution model (disk-based batch vs. in-memory batch and streaming), performance, and developer ergonomics.
- Initialize a local or cluster `SparkSession` in **PySpark**, inspect DataFrame schemas, and execute relational transformations (`select`, `selectExpr`, `filter`, `withColumn`, `groupBy`, `join`).
- Register temporary SQL views with `createOrReplaceTempView` and combine the PySpark DataFrame API with equivalent `spark.sql(...)` queries.

---

## Session Map

```mermaid
flowchart LR
    subgraph B["1. Big Data Foundations"]
        B1["Units (bit to YB)"] --> B2["3 Vs: Volume, Velocity, Variety"]
        B2 --> B3["Structured / Semi- / Unstructured"]
    end

    subgraph H["2. Apache Hadoop"]
        H1["HDFS (NameNode, DataNode, 128 MB Blocks)"] --> H2["YARN (Resource Manager)"]
        H2 --> H3["MapReduce (Map -> Shuffle/Sort -> Reduce)"]
    end

    subgraph S["3. Apache Spark & SQL"]
        S1["SparkSession & Core Modules"] --> S2["DataFrame API (select, filter, groupBy, join)"]
        S2 --> S3["Spark SQL Temp Views & Queries"]
    end

    B --> H --> S
```

| Notebook | Focus | Key APIs & Operations |
| :--- | :--- | :--- |
| [01 · PySpark Introduction](notebooks/01_pyspark_introduction.ipynb) | Session setup & basic DataFrames | `SparkSession`, `createDataFrame`, `printSchema`, `show`, `select`, `filter`, `selectExpr` |
| [02 · PySpark SQL & Relational Queries](notebooks/02_pyspark_sql.ipynb) | Multi-table SQL analytics | `createOrReplaceTempView`, `spark.catalog`, `spark.sql`, `withColumn`, `cast`, `describe`, `groupBy`, `join` |

---

## 1. Big Data Foundations

### 1.1 Storage Units and Scale

Before designing distributed pipelines, it helps to ground the scale of binary data units (using the IEC/binary 1024-step convention standard in operating systems and distributed filesystems):

| Unit | Symbol | Relative Size | Approximate Bytes |
| :--- | :---: | :--- | :--- |
| Bit | bit | 1 bit | $1/8$ B |
| Byte | B | 8 bits | $1$ |
| Kilobyte | KB | 1,024 B | $2^{10}$ |
| Megabyte | MB | 1,024 KB | $2^{20}$ |
| Gigabyte | GB | 1,024 MB | $2^{30}$ |
| Terabyte | TB | 1,024 GB | $2^{40}$ |
| Petabyte | PB | 1,024 TB | $2^{50}$ |
| Exabyte | EB | 1,024 PB | $2^{60}$ |
| Zettabyte | ZB | 1,024 EB | $2^{70}$ |
| Yottabyte | YB | 1,024 ZB | $2^{80}$ |

### 1.2 Definition, Types, and the 3 Vs

**Big Data** refers to collections of datasets that are too large, fast-moving, or complex to store, manage, and analyze efficiently with traditional single-machine applications.

**Data categories:**

- **Structured data:** Fixed tabular schemas with defined column types (e.g., SQL tables, CSV files, Parquet logs).
- **Semi-structured data:** Self-describing hierarchical or tagged records without a rigid tabular schema (e.g., JSON, XML, YAML).
- **Unstructured data:** Raw artifacts with no predefined schema (e.g., images, video, audio, free-form text documents).

**The 3 Vs of Big Data:**

| Dimension | Meaning | Typical Engineering Challenge |
| :--- | :--- | :--- |
| **Volume** | Total size of data stored (GB → PB+) | Exceeds single-node RAM and disk; requires horizontal sharding and replication |
| **Velocity** | Rate at which data is generated and ingested | Requires low-latency streaming pipelines rather than nightly batch dumps |
| **Variety** | Diversity of formats and sources | Requires schema-on-read engines and unified APIs across tables, JSON, text, and media |

Major application domains include healthcare records and imaging, financial fraud detection, retail/e-commerce recommendation systems, telecommunications telemetry, and education analytics.

---

## 2. The Apache Hadoop Ecosystem

**Apache Hadoop** is an open-source framework for distributed storage and batch processing of massive datasets across clusters of commodity hardware. Its architecture is built on three core components:

1. **HDFS (Hadoop Distributed File System):** Fault-tolerant distributed storage layer.
2. **YARN (Yet Another Resource Negotiator):** Cluster resource management and job scheduling layer.
3. **MapReduce:** Parallel batch programming model for processing large key-value datasets.

### 2.1 HDFS Architecture

HDFS splits large files into fixed-size **blocks** (default size **128 MB**) and replicates them across multiple machines so that individual hardware failures do not cause data loss:

- **NameNode (Master):** Stores file-system metadata—directory tree, permissions, file-to-block mappings, and DataNode locations. It does not store the block bytes themselves.
- **DataNode (Worker):** Stores actual data blocks on local disks, serves read/write requests from clients, and periodically reports heartbeats and block status to the NameNode.

In single-node (**pseudo-distributed**) mode, both master and worker daemons run as separate processes on one machine for local learning and integration testing.

### 2.2 MapReduce Execution Pipeline

Hadoop MapReduce decomposes a distributed computation into two user-defined functions (**Map** and **Reduce**) connected by a framework-managed data movement pipeline:

```mermaid
flowchart LR
    R["InputReader\n(Split into 128 MB blocks)"] --> M["MapFunction\n(Emit intermediate key, value)"]
    M --> P["PartitionFunction\n(Hash key -> Reducer ID)"]
    P --> S["Shuffle & Sort\n(Group and sort by key)"]
    S --> Red["ReduceFunction\n(Aggregate values per key)"]
```

| Stage | Responsibility | Classic WordCount Example |
| :--- | :--- | :--- |
| **InputReader** | Reads raw HDFS blocks and splits them into input records | Splits text file into lines |
| **Map** | Transforms each record into zero or more intermediate `(key, value)` pairs | Emits `(word, 1)` for each token |
| **Partition** | Routes intermediate keys consistently to target reducers | `hash(word) % num_reducers` |
| **Shuffle & Sort** | Transfers map outputs across the network and sorts by key | Groups `(apple, [1, 1, 1])` |
| **Reduce** | Aggregates all values sharing the same key into final output | Emits `(apple, 3)` |

### 2.3 Pseudo-Distributed Configuration Summary

In a classic single-node Hadoop deployment (requiring Java 8+ and SSH access), four XML configuration files under `$HADOOP_HOME/etc/hadoop/` wire the cluster together:

| File | Key Property | Example Value |
| :--- | :--- | :--- |
| `core-site.xml` | `fs.default.name` / `fs.defaultFS` | `hdfs://localhost:9000` |
| `hdfs-site.xml` | `dfs.replication` | `1` (single-node mode; typically `3` in production) |
| `mapred-site.xml` | `mapreduce.framework.name` | `yarn` |
| `yarn-site.xml` | `yarn.nodemanager.aux-services` | `mapreduce_shuffle` |

Once configured, you format the NameNode (`hdfs namenode -format`), launch HDFS daemons (`start-dfs.sh`), upload files (`hdfs dfs -put`), run jobs (e.g., regex search with `hadoop jar ... grep`), and inspect results (`hdfs dfs -cat`).

---

## 3. Apache Spark and Spark SQL

### 3.1 Why Spark Superseded MapReduce

**Apache Spark** is a unified analytics engine for large-scale distributed data processing. While Hadoop MapReduce writes intermediate outputs to HDFS between every job stage, Spark keeps working datasets **in memory** across stages using a Directed Acyclic Graph (DAG) execution scheduler.

| Aspect | Hadoop MapReduce | Apache Spark |
| :--- | :--- | :--- |
| **Primary execution model** | Disk-based batch processing | In-memory DAG processing (batch & streaming) |
| **Typical speed (iterative workloads)** | Baseline | Up to ~10–100x faster (avoids disk round-trips) |
| **Workloads supported** | Batch jobs | Batch, Structured Streaming, SQL, MLlib, GraphX |
| **Primary implementation language** | Java | Scala (with Python, Java, SQL, and R APIs) |
| **Hardware cost trade-off** | Lower RAM requirement; disk-bound | Higher RAM requirement; memory-bound |

### 3.2 Spark Modules and PySpark

The Spark ecosystem layers specialized libraries on top of **Spark Core**:

- **Spark SQL:** Structured data processing with DataFrames and ANSI SQL via the Catalyst query optimizer.
- **Structured Streaming:** Incremental, fault-tolerant stream processing using the same DataFrame API.
- **MLlib:** Distributed machine learning pipelines (feature transformers, regression, classification, clustering).
- **GraphX:** Distributed graph computation and graph-parallel algorithms.

**PySpark** exposes these engines to Python developers. The single entry point in modern Spark (2.x/3.x) is `SparkSession`:

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("BigDataSQL").master("local[*]").getOrCreate()
```

### 3.3 DataFrame API vs. Spark SQL

Because both the PySpark DataFrame API and `spark.sql(...)` compile down to the same **Catalyst logical and physical execution plan**, you can freely mix programmatic pipelines and SQL queries with identical performance:

| Task | PySpark DataFrame API | Equivalent Spark SQL |
| :--- | :--- | :--- |
| **Select columns** | `df.select("origin", "dest", "carrier")` | `SELECT origin, dest, carrier FROM flights` |
| **Computed expression** | `df.withColumn("duration_hours", df.air_time / 60)` | `SELECT *, air_time / 60 AS duration_hours FROM flights` |
| **Filter rows** | `df.filter(df.duration_hours > 5)` | `SELECT * FROM flights WHERE duration_hours > 5` |
| **Compound filter** | `df.filter((df.origin == "SEA") & (df.dest == "PDX"))` | `SELECT * FROM flights WHERE origin = 'SEA' AND dest = 'PDX'` |
| **Group aggregation** | `df.groupBy("origin").avg("air_time")` | `SELECT origin, AVG(air_time) FROM flights GROUP BY origin` |
| **Left outer join** | `flights.join(airports, on="dest", how="leftouter")` | `SELECT * FROM flights f LEFT OUTER JOIN airports a ON f.dest = a.dest` |

> [!TIP]
> **Schema casting matters:** When reading CSV files with `spark.read.csv(path, header=True)` without `inferSchema=True`, every column defaults to `string`. Always explicitly cast numeric columns (e.g., `df.distance.cast("float")`, `df.air_time.cast("float")`) before computing `min`, `max`, `avg`, or `sum` so ordering is numeric rather than lexicographic (otherwise `"991"` sorts above `"1009"`!).

### 3.4 Key Execution Principles

- **Lazy evaluation:** Transformations (`select`, `filter`, `withColumn`, `groupBy`, `join`) only build a DAG plan. Computation starts only when an **action** (`show`, `collect`, `count`, `write`) is triggered.
- **Temporary views:** Calling `df.createOrReplaceTempView("flights")` registers a session-scoped table in `spark.catalog` so SQL queries can reference it without writing intermediate files to disk.
- **Graceful cleanup:** Always call `spark.stop()` at the end of a standalone script or notebook to release JVM resources cleanly.

---

## 4. Summary & References

- **Scale demands distribution:** Once datasets grow beyond single-node RAM/disk (Volume, Velocity, Variety), distributed storage (HDFS blocks + replication) and parallel execution (MapReduce or Spark DAGs) become essential.
- **Spark unifies batch and SQL:** `SparkSession`, typed DataFrames, and `spark.sql(...)` share the Catalyst optimizer, allowing seamless switching between Python transformations and SQL queries.
- **References:**
  - Apache Hadoop Documentation (HDFS, YARN, MapReduce): <https://hadoop.apache.org/docs/stable/>
  - Apache Spark SQL, DataFrames and Datasets Guide: <https://spark.apache.org/docs/latest/sql-programming-guide.html>
  - PySpark API Reference: <https://spark.apache.org/docs/latest/api/python/>
  - Dean, J. & Ghemawat, S. (2004). *MapReduce: Simplified Data Processing on Large Clusters*. OSDI.
  - Zaharia, M. et al. (2016). *Apache Spark: A Unified Engine for Big Data Processing*. Communications of the ACM.
