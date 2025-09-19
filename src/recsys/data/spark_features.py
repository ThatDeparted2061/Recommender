"""Distributed feature engineering with Apache Spark.

Computes user-, item-, and interaction-level features from the raw MovieLens
tables and writes them as partitioned Parquet for downstream training of the
XGBoost re-ranker. The job runs on ``local[*]`` by default but the same code
path scales to a standalone/YARN/K8s Spark cluster by overriding ``spark.master``.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def build_spark(cfg) -> SparkSession:
    sc = cfg.features.spark
    return (
        SparkSession.builder.appName("recsys-feature-engineering")
        .master(sc["master"])
        .config("spark.sql.shuffle.partitions", sc["shuffle_partitions"])
        .config("spark.executor.memory", sc["executor_memory"])
        .config("spark.driver.memory", sc["driver_memory"])
        .getOrCreate()
    )


def user_features(ratings: DataFrame) -> DataFrame:
    max_ts = ratings.agg(F.max("timestamp")).first()[0]
    return ratings.groupBy("userId").agg(
        F.count("*").alias("user_activity_count"),
        F.avg("rating").alias("user_mean_rating"),
        F.stddev("rating").alias("user_rating_std"),
        ((F.lit(max_ts) - F.max("timestamp")) / 86400).alias("user_recency_days"),
        F.approx_count_distinct("movieId").alias("user_unique_items"),
    )


def item_features(ratings: DataFrame, movies: DataFrame) -> DataFrame:
    stats = ratings.groupBy("movieId").agg(
        F.count("*").alias("item_popularity"),
        F.avg("rating").alias("item_mean_rating"),
        F.count("rating").alias("item_rating_count"),
    )
    genres = movies.withColumn("genre_count", F.size(F.split("genres", "\\|")))
    return stats.join(genres.select("movieId", "genre_count"), "movieId", "left")


def interaction_features(ratings: DataFrame) -> DataFrame:
    w = Window.partitionBy("userId").orderBy("timestamp")
    return ratings.withColumn(
        "days_since_last_interaction",
        (F.col("timestamp") - F.lag("timestamp").over(w)) / 86400,
    ).na.fill({"days_since_last_interaction": 0.0})


def main() -> None:
    cfg = load_config()
    raw = Path(cfg.paths.raw_dir) / "ml-25m"
    out = Path(cfg.paths.features_dir)
    out.mkdir(parents=True, exist_ok=True)

    spark = build_spark(cfg)
    log.info("Spark session started: %s", spark.version)

    ratings = spark.read.csv(str(raw / "ratings.csv"), header=True, inferSchema=True)
    movies = spark.read.csv(str(raw / "movies.csv"), header=True, inferSchema=True)

    uf = user_features(ratings)
    itf = item_features(ratings, movies)
    inf = interaction_features(ratings)

    uf.write.mode("overwrite").parquet(str(out / "user_features"))
    itf.write.mode("overwrite").parquet(str(out / "item_features"))
    inf.write.mode("overwrite").parquet(str(out / "interaction_features"))

    log.info("Feature tables written to %s", out)
    spark.stop()


if __name__ == "__main__":
    main()
