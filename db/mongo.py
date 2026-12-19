#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""MongoDB storage layer for extracted Vietnamese document metadata and OCR results."""

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId
from dotenv import load_dotenv
from pymongo import ASCENDING, DESCENDING, MongoClient

load_dotenv()


def _serialize_doc(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Convert MongoDB ObjectId and datetime fields to JSON-serializable values."""
    if doc is None:
        return None
    result = dict(doc)
    if "_id" in result:
        result["id"] = str(result.pop("_id"))
    for key in ("created_at", "updated_at"):
        if isinstance(result.get(key), datetime):
            result[key] = result[key].isoformat()
    return result


class MongoDocumentStore:
    """Repository for storing and querying Document AI outputs in MongoDB."""

    def __init__(
        self,
        uri: Optional[str] = None,
        db_name: Optional[str] = None,
    ):
        self.uri = uri or os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        self.db_name = db_name or os.getenv("MONGODB_DB", "vietnamese_document_ai")
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
        self.db = self.client[self.db_name]
        self.documents = self.db["documents"]
        self.ocr_pages = self.db["ocr_pages"]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """Create indexes for common metadata lookups and OCR page joins."""
        self.documents.create_index([("created_at", DESCENDING)])
        self.documents.create_index([("metadata.so_ky_hieu", ASCENDING)])
        self.documents.create_index([("metadata.loai_van_ban", ASCENDING)])
        self.ocr_pages.create_index([("document_id", ASCENDING), ("page", ASCENDING)])

    def ping(self) -> bool:
        """Verify that the MongoDB server is reachable."""
        self.client.admin.command("ping")
        return True

    def save_document(
        self,
        filename: str,
        metadata: Dict[str, Any],
        ocr_result: Optional[Dict[str, Any]] = None,
        save_raw_boxes: bool = False,
        file_path: Optional[str] = None,
    ) -> str:
        """
        Save extracted 7-field metadata (and optionally OCR text/boxes) to MongoDB.

        Returns the inserted document's string ID.
        """
        now = datetime.now(timezone.utc)
        doc_payload: Dict[str, Any] = {
            "filename": filename,
            "file_path": file_path,
            "status": "error" if "error" in metadata else "completed",
            "metadata": metadata,
            "created_at": now,
            "updated_at": now,
        }

        if ocr_result:
            doc_payload["total_pages"] = ocr_result.get("total_pages", 0)
            doc_payload["ocr_content"] = ocr_result.get("content", [])

        inserted = self.documents.insert_one(doc_payload)
        doc_id = str(inserted.inserted_id)

        if save_raw_boxes and ocr_result and ocr_result.get("pages"):
            page_records = [
                {
                    "document_id": doc_id,
                    "page": page_data.get("page"),
                    "image_size": page_data.get("image_size"),
                    "results": page_data.get("results", []),
                }
                for page_data in ocr_result["pages"]
            ]
            if page_records:
                self.ocr_pages.insert_many(page_records)

        return doc_id

    def get_document(self, doc_id: str, include_ocr_pages: bool = False) -> Optional[Dict[str, Any]]:
        """Fetch a single document by ID, optionally including per-page bounding boxes."""
        if not ObjectId.is_valid(doc_id):
            return None
        doc = _serialize_doc(self.documents.find_one({"_id": ObjectId(doc_id)}))
        if doc and include_ocr_pages:
            pages = list(
                self.ocr_pages.find({"document_id": doc_id}, {"_id": 0}).sort("page", ASCENDING)
            )
            doc["ocr_pages"] = pages
        return doc

    def list_documents(
        self,
        limit: int = 50,
        skip: int = 0,
        loai_van_ban: Optional[str] = None,
        so_ky_hieu: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List saved documents with optional filtering by document type or code."""
        query: Dict[str, Any] = {}
        if loai_van_ban:
            query["metadata.loai_van_ban"] = {"$regex": loai_van_ban, "$options": "i"}
        if so_ky_hieu:
            query["metadata.so_ky_hieu"] = {"$regex": so_ky_hieu, "$options": "i"}

        cursor = (
            self.documents.find(query, {"ocr_content": 0})
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return [_serialize_doc(d) for d in cursor]

    def update_metadata(self, doc_id: str, metadata_updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Update one or more fields inside a document's metadata."""
        if not ObjectId.is_valid(doc_id):
            return None
        set_fields = {f"metadata.{k}": v for k, v in metadata_updates.items()}
        set_fields["updated_at"] = datetime.now(timezone.utc)
        self.documents.update_one({"_id": ObjectId(doc_id)}, {"$set": set_fields})
        return self.get_document(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its associated OCR pages."""
        if not ObjectId.is_valid(doc_id):
            return False
        res = self.documents.delete_one({"_id": ObjectId(doc_id)})
        self.ocr_pages.delete_many({"document_id": doc_id})
        return res.deleted_count > 0

    def close(self) -> None:
        """Close the MongoDB client connection."""
        self.client.close()
