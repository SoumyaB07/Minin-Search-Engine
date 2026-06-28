/*
 * Mini Search Engine
 * Author: Soumya Bhanushali
 * Description: A simple search engine using Inverted Index + TF-IDF ranking
 * Concepts: Hash Maps, String Processing, Ranking Algorithms
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <cmath>
#include <algorithm>
#include <filesystem>

using namespace std;
namespace fs = std::filesystem;

// ─────────────────────────────────────────────
// Data Structures
// ─────────────────────────────────────────────

// Stores term frequency per document
// inverted_index[word] = { docID -> frequency }
map<string, map<int, int>> inverted_index;

// Stores document names by ID
map<int, string> doc_names;

// Total word count per document (for TF calculation)
map<int, int> doc_word_count;

int total_docs = 0;

// ─────────────────────────────────────────────
// Utility: Lowercase & clean a word
// ─────────────────────────────────────────────
string clean_word(const string& word) {
    string result = "";
    for (char c : word) {
        if (isalpha(c)) result += tolower(c);
    }
    return result;
}

// ─────────────────────────────────────────────
// Build Inverted Index from a document
// Time Complexity: O(N) per document, N = words
// ─────────────────────────────────────────────
void index_document(int doc_id, const string& filepath) {
    ifstream file(filepath);
    if (!file.is_open()) {
        cerr << "Could not open file: " << filepath << endl;
        return;
    }

    string word;
    int word_count = 0;

    while (file >> word) {
        string cleaned = clean_word(word);
        if (!cleaned.empty()) {
            inverted_index[cleaned][doc_id]++;
            word_count++;
        }
    }

    doc_word_count[doc_id] = word_count;
    file.close();
}

// ─────────────────────────────────────────────
// TF (Term Frequency) = occurrences / total words in doc
// ─────────────────────────────────────────────
double compute_tf(int freq, int total_words) {
    return (double)freq / total_words;
}

// ─────────────────────────────────────────────
// IDF (Inverse Document Frequency)
// IDF = log(total_docs / docs containing term)
// Higher IDF → rarer term → more important
// ─────────────────────────────────────────────
double compute_idf(const string& term) {
    if (inverted_index.find(term) == inverted_index.end()) return 0;
    int docs_with_term = inverted_index[term].size();
    return log((double)total_docs / docs_with_term);
}

// ─────────────────────────────────────────────
// TF-IDF Score = TF * IDF
// ─────────────────────────────────────────────
double compute_tfidf(const string& term, int doc_id) {
    if (inverted_index.find(term) == inverted_index.end()) return 0;
    if (inverted_index[term].find(doc_id) == inverted_index[term].end()) return 0;

    int freq = inverted_index[term][doc_id];
    double tf = compute_tf(freq, doc_word_count[doc_id]);
    double idf = compute_idf(term);
    return tf * idf;
}

// ─────────────────────────────────────────────
// Search: multi-word query with TF-IDF ranking
// ─────────────────────────────────────────────
void search(const string& query) {
    istringstream ss(query);
    string word;
    vector<string> query_terms;

    while (ss >> word) {
        string cleaned = clean_word(word);
        if (!cleaned.empty()) query_terms.push_back(cleaned);
    }

    // Accumulate TF-IDF scores across all query terms
    map<int, double> scores;  // doc_id -> score

    for (const string& term : query_terms) {
        if (inverted_index.find(term) == inverted_index.end()) continue;
        for (auto& [doc_id, freq] : inverted_index[term]) {
            scores[doc_id] += compute_tfidf(term, doc_id);
        }
    }

    if (scores.empty()) {
        cout << "\n  No results found for: \"" << query << "\"\n" << endl;
        return;
    }

    // Sort by descending TF-IDF score
    vector<pair<double, int>> ranked;
    for (auto& [doc_id, score] : scores) {
        ranked.push_back({score, doc_id});
    }
    sort(ranked.rbegin(), ranked.rend());

    cout << "\n  Search Results for: \"" << query << "\"" << endl;
    cout << "  " << string(40, '-') << endl;

    int rank = 1;
    for (auto& [score, doc_id] : ranked) {
        cout << "  #" << rank++ << " | " << doc_names[doc_id]
             << "  [Score: " << fixed << setprecision(4) << score << "]" << endl;
    }
    cout << endl;
}

// ─────────────────────────────────────────────
// Show all indexed terms (for demo/debug)
// ─────────────────────────────────────────────
void show_index_stats() {
    cout << "\n  Index Stats:" << endl;
    cout << "  Total documents : " << total_docs << endl;
    cout << "  Unique terms    : " << inverted_index.size() << endl;
    cout << endl;
}

// ─────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────
int main() {
    cout << "\n╔══════════════════════════════════════╗" << endl;
    cout << "║        Mini Search Engine v1.0       ║" << endl;
    cout << "╚══════════════════════════════════════╝\n" << endl;

    // ── Index sample documents ──
    // You can add your own .txt files inside a /docs/ folder
    vector<string> files = {
        "docs/doc1.txt",
        "docs/doc2.txt",
        "docs/doc3.txt"
    };

    cout << "  Indexing documents...\n";
    for (const string& filepath : files) {
        ifstream test(filepath);
        if (test.good()) {
            doc_names[total_docs] = filepath;
            index_document(total_docs, filepath);
            cout << "  ✔ Indexed: " << filepath << endl;
            total_docs++;
        }
    }

    if (total_docs == 0) {
        cout << "\n  [!] No documents found. Please create a /docs/ folder" << endl;
        cout << "      with .txt files to index.\n" << endl;
        return 1;
    }

    show_index_stats();

    // ── Interactive search loop ──
    string query;
    cout << "  Type a search query (or 'exit' to quit):\n" << endl;

    while (true) {
        cout << "  > ";
        getline(cin, query);
        if (query == "exit" || query == "quit") break;
        if (!query.empty()) search(query);
    }

    cout << "\n  Goodbye!\n" << endl;
    return 0;
}
