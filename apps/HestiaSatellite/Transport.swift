import CryptoKit
import Foundation
import Security

struct Device: Decodable, Identifiable {
    struct Reading: Decodable {
        let value: String?
        let power: Bool?
        let brightness: Double?
    }
    let ID, Room, Name, Kind: String
    let State: Reading?
    var id: String { self.ID }
}
struct Dashboard: Decodable {
    struct Assignment: Decodable {
        let Name, Room, Language: String
        let Control: Bool
    }
    let Profile: Assignment
    let Speech: String
    let Devices: [Device]
}
struct Answer: Decodable {
    struct Plan: Decodable { let Scope: String }
    let ID, InputText, Result, Status: String
    struct Series: Decodable {
        struct Point: Decodable {
            let Time: Int64
            let Value: Double
        }
        let Label, Unit: String
        let Points: [Point]
    }
    let SeriesData: [Series]?
    let ResolvedTarget: Device?
    private enum CodingKeys: String, CodingKey {
        case SeriesData = "Series"
        case ResolvedTarget, ID, InputText, Result, Status, Candidates, Proposal, Timing
    }
    let Candidates: [Device]?
    let Proposal: Plan?
    let Timing: [String: Int]?
}

private final class Pin: NSObject, URLSessionDelegate, URLSessionTaskDelegate {
    let digest: String
    init(_ value: String) { digest = value }
    func urlSession(
        _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
            let trust = challenge.protectionSpace.serverTrust,
            let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first,
            SHA256.hash(data: SecCertificateCopyData(leaf) as Data).map({ String(format: "%02x", $0) }).joined()
                == digest
        else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        completionHandler(.useCredential, URLCredential(trust: trust))
    }
    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

final class Transport {
    private let session: URLSession
    private let base: URL
    private let token: String
    private let pin: String
    init(host: String, credential: String) throws {
        let fields = credential.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        guard fields.count == 2, fields.allSatisfy({ $0.count == 64 && $0.allSatisfy(\.isHexDigit) }),
            !host.isEmpty, host.allSatisfy({ $0.isLetter || $0.isNumber || ".-".contains($0) }),
            let url = URL(string: "https://\(host):8788/v1/")
        else { throw URLError(.badURL) }
        base = url
        pin = fields[0]
        token = fields[1]
        let config = URLSessionConfiguration.ephemeral
        config.tlsMinimumSupportedProtocolVersion = .TLSv13
        config.urlCache = nil
        config.urlCredentialStorage = nil
        config.httpCookieStorage = nil
        config.waitsForConnectivity = false
        config.allowsCellularAccess = false
        session = URLSession(configuration: config, delegate: Pin(pin), delegateQueue: nil)
    }
    deinit { session.invalidateAndCancel() }

    func send<T: Decodable>(
        _ path: String, json: [String: String] = [:], audio: Data? = nil,
        headers: [String: String] = [:]
    ) async throws -> T {
        try Task.checkCancellation()
        var request = URLRequest(
            url: base.appendingPathComponent(path), timeoutInterval: ["status", "cancel"].contains(path) ? 6 : 60)
        request.httpMethod = "POST"
        request.allHTTPHeaderFields = headers
        request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        request.setValue(
            audio == nil ? "application/json" : "audio/pcm;rate=16000;channels=1;format=s16le",
            forHTTPHeaderField: "Content-Type")
        request.httpBody = try audio ?? JSONEncoder().encode(json)
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        if http.statusCode == 409 { throw URLError(.resourceUnavailable) }
        guard http.statusCode == 200 else { throw URLError(.cannotConnectToHost) }
        return try JSONDecoder().decode(T.self, from: data)
    }

    func pair() async throws -> String {
        let reply: [String: String] = try await send("pair")
        guard let key = reply["Token"] else { throw URLError(.cannotParseResponse) }
        return pin + "." + key
    }
}

enum Vault {
    static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "HestiaSatellite", kSecAttrAccount as String: "host",
    ]
    static func read() -> String {
        var request = query
        request[kSecReturnData as String] = true
        var item: CFTypeRef?
        guard SecItemCopyMatching(request as CFDictionary, &item) == errSecSuccess, let data = item as? Data else {
            return ""
        }
        return String(decoding: data, as: UTF8.self)
    }
    static func save(_ credential: String) throws {
        let data = Data(credential.utf8)
        let update = [kSecValueData as String: data]
        var status = SecItemUpdate(query as CFDictionary, update as CFDictionary)
        if status == errSecItemNotFound {
            var entry = query
            entry[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            entry[kSecValueData as String] = data
            status = SecItemAdd(entry as CFDictionary, nil)
        }
        guard status == errSecSuccess else { throw CocoaError(.fileWriteNoPermission) }
    }
}

final class Discovery: NSObject, ObservableObject, NetServiceBrowserDelegate, NetServiceDelegate {
    private let browser = NetServiceBrowser()
    private var services: [NetService] = []
    @Published var hosts: [String] = []
    override init() {
        super.init()
        browser.delegate = self
        browser.searchForServices(ofType: "_hestia._tcp.", inDomain: "local.")
    }
    func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
        services.append(service)
        service.delegate = self
        service.resolve(withTimeout: 5)
    }
    func netServiceDidResolveAddress(_ sender: NetService) {
        if let host = sender.hostName?.trimmingCharacters(in: CharacterSet(charactersIn: ".")),
            !hosts.contains(host)
        {
            hosts.append(host)
        }
    }
    func netServiceBrowser(_ browser: NetServiceBrowser, didRemove service: NetService, moreComing: Bool) {
        if let name = services.first(where: { $0 == service })?.hostName { hosts.removeAll { $0 + "." == name } }
        services.removeAll { $0 == service }
    }
}
